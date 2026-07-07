import torch
import torch.nn as nn
import copy
import math
import torch.nn.functional as F


def get_clones(module, n_views):
    return nn.ModuleList([copy.deepcopy(module) for _ in range(n_views)])


def set_embedding_model(d_list, d_out):
    return nn.ModuleList([nn.Linear(d, d_out) for d in d_list])


def set_re_embedding_model(d_list, d_out):
    return nn.ModuleList([nn.Linear(d_out, d) for d in d_list])


class Norm(nn.Module):
    def __init__(self, d_model, eps=1e-6):
        super().__init__()

        self.size = d_model

        # create two learnable parameters to calibrate normalisation
        self.alpha = nn.Parameter(torch.ones(self.size))
        self.bias = nn.Parameter(torch.zeros(self.size))

        self.eps = eps

    def forward(self, x):
        norm = self.alpha * (x - x.mean(dim=-1, keepdim=True)) \
               / (x.std(dim=-1, keepdim=True) + self.eps) + self.bias
        return norm


def attention(q, k, v, d_k, mask=None, dropout=None):
    scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(d_k)  # scores shape is [bs heads view view]
    if mask is not None:
        mask = mask.unsqueeze(1).float()
        # mask = mask.unsqueeze(-1).matmul(mask.unsqueeze(-2))  # mask shape is [bs 1 view view]

        # new mask
        _, _, views = mask.size()
        # 在 v 维度上复制，形成 b*1*v*v 的矩阵
        mask = mask.repeat(1, 1, views).reshape(-1, 1, views, views)
        # 创建单位矩阵，用于将对角线置0
        identity_matrix = torch.eye(views, device=mask.device).unsqueeze(0).unsqueeze(0)
        # 将对角线元素置0
        mask = mask * (1 - identity_matrix)

        scores = scores.masked_fill(mask == 0, -1e9)  # mask invalid view

    scores = F.softmax(scores, dim=-1)

    if dropout is not None:
        scores = dropout(scores)
    output = torch.matmul(scores, v)
    return output


class MultiHeadAttention(nn.Module):
    def __init__(self, heads, d_model, dropout=0.1):
        super().__init__()

        self.d_model = d_model
        self.d_k = d_model // heads
        self.h = heads

        self.q_linear = nn.Linear(d_model, d_model)
        self.v_linear = nn.Linear(d_model, d_model)
        self.k_linear = nn.Linear(d_model, d_model)

        self.dropout = nn.Dropout(dropout)
        self.out = nn.Linear(d_model, d_model)

    def forward(self, q, k, v, mask=None):
        bs = q.size(0)

        # perform linear operation and split into N heads
        k = self.k_linear(k).view(bs, -1, self.h, self.d_k)
        q = self.q_linear(q).view(bs, -1, self.h, self.d_k)
        v = self.v_linear(v).view(bs, -1, self.h, self.d_k)

        # transpose to get dimensions bs * N * sl * d_model/h
        k = k.transpose(1, 2)
        q = q.transpose(1, 2)
        v = v.transpose(1, 2)

        # calculate attention using function we will define next
        scores = attention(q, k, v, self.d_k, mask, self.dropout)
        # concatenate heads and put through final linear layer
        concat = scores.transpose(1, 2).contiguous() \
            .view(bs, -1, self.d_model)
        output = self.out(concat)

        return output


class FeedForward(nn.Module):
    def __init__(self, d_model, d_ff=2048, dropout=0.2):
        super().__init__()

        # We set d_ff as a default to 2048
        self.linear_1 = nn.Linear(d_model, d_ff)
        self.dropout_1 = nn.Dropout(dropout)
        self.linear_2 = nn.Linear(d_ff, d_model)
        self.dropout_2 = nn.Dropout(dropout)

    def forward(self, x):
        x = self.dropout_1(F.relu(self.linear_1(x)))
        x = self.dropout_2(self.linear_2(x))
        return x


class EncoderLayer(nn.Module):
    def __init__(self, d_model, heads, dropout=0.1):
        super().__init__()
        self.norm_1 = Norm(d_model)
        self.norm_2 = Norm(d_model)
        self.attn = MultiHeadAttention(heads, d_model, dropout=dropout)
        self.ff = FeedForward(d_model, dropout=dropout)
        self.dropout_1 = nn.Dropout(dropout)
        self.dropout_2 = nn.Dropout(dropout)

    def forward(self, x, mask):
        x2 = self.norm_1(x)

        x = x + self.dropout_1(self.attn(x2, x2, x2, mask))
        x2 = self.norm_2(x)
        x = x + self.dropout_2(self.ff(x2))
        return x


class Encoder(nn.Module):
    def __init__(self, d_model, n_views, heads, dropout):
        super().__init__()
        self.n_views = n_views

        # self.pe = PositionalEncoder(d_model, dropout=dropout)
        self.layers = get_clones(EncoderLayer(d_model, heads, dropout), n_views)
        self.norm = Norm(d_model)

    def forward(self, src, mask):
        x = src
        # x = self.embed(src)
        # x = self.pe(x)
        for i in range(self.n_views):
            x = self.layers[i](x, mask)
        return self.norm(x)


class DecoderLayer(nn.Module):
    def __init__(self, d_model, heads, dropout=0.1):
        super().__init__()
        self.norm_1 = Norm(d_model)
        self.norm_2 = Norm(d_model)
        self.norm_3 = Norm(d_model)

        self.dropout_1 = nn.Dropout(dropout)
        self.dropout_2 = nn.Dropout(dropout)
        self.dropout_3 = nn.Dropout(dropout)

        self.attn_1 = MultiHeadAttention(heads, d_model, dropout=dropout)
        self.attn_2 = MultiHeadAttention(heads, d_model, dropout=dropout)
        self.ff = FeedForward(d_model, dropout=dropout)

    def forward(self, x, e_outputs, src_mask, trg_mask):
        x2 = self.norm_1(x)
        x = x + self.dropout_1(self.attn_1(x2, x2, x2, trg_mask))
        x2 = self.norm_2(x)
        x = x + self.dropout_2(self.attn_2(x2, e_outputs, e_outputs, src_mask))
        x2 = self.norm_3(x)
        x = x + self.dropout_3(self.ff(x2))
        return x


class Decoder(nn.Module):
    def __init__(self, d_model, n_views, heads, dropout):
        super().__init__()
        self.n_views = n_views

        # self.pe = PositionalEncoder(d_model, dropout=dropout)
        self.layers = get_clones(DecoderLayer(d_model, heads, dropout), n_views)
        self.norm = Norm(d_model)

    def forward(self, trg, e_outputs, src_mask, trg_mask):
        x = trg
        for i in range(self.n_views):
            x = self.layers[i](x, e_outputs, src_mask, trg_mask)
        return self.norm(x)


class Transformer(nn.Module):
    def __init__(self, d_model, n_views, heads, dropout):
        super().__init__()
        self.encoder = Encoder(d_model, n_views, heads, dropout)
        # self.decoder = Encoder(src_vocab, d_model, 1, heads, dropout)
        # self.out = nn.Linear(d_model, trg_vocab)

    def forward(self, src, src_mask):
        e_outputs = self.encoder(src, src_mask)
        # print("DECODER")

        # d_output = self.decoder(e_outputs, src_mask)
        # output = self.out(d_output)
        return e_outputs


class Prediction(nn.Module):
    """Dual prediction module that projects features from corresponding latent space."""

    def __init__(self,
                 prediction_dim,
                 activation='relu',
                 batchnorm=True):
        """Constructor.

        Args:
          prediction_dim: Should be a list of ints, hidden sizes of
            prediction network, the last element is the size of the latent representation of autoencoder.
          activation: Including "sigmoid", "tanh", "relu", "leakyrelu". We recommend to
            simply choose relu.
          batchnorm: if provided should be a bool type. It provided whether to use the
            batchnorm in autoencoders.
        """
        super(Prediction, self).__init__()

        self._depth = len(prediction_dim) - 1
        self._activation = activation
        self._prediction_dim = prediction_dim

        encoder_layers = []
        for i in range(self._depth):
            encoder_layers.append(
                nn.Linear(self._prediction_dim[i], self._prediction_dim[i + 1]))
            if batchnorm:
                encoder_layers.append(nn.BatchNorm1d(self._prediction_dim[i + 1]))
            if self._activation == 'sigmoid':
                encoder_layers.append(nn.Sigmoid())
            elif self._activation == 'leakyrelu':
                encoder_layers.append(nn.LeakyReLU(0.2, inplace=True))
            elif self._activation == 'tanh':
                encoder_layers.append(nn.Tanh())
            elif self._activation == 'relu':
                encoder_layers.append(nn.ReLU())
            else:
                raise ValueError('Unknown activation type %s' % self._activation)
        # encoder_layers.append(nn.Softmax(dim=1))
        self._encoder = nn.Sequential(*encoder_layers)

    def encoder(self, x):
        """Encode sample features.

            Args:
              x: [num, feat_dim] float tensor.

            Returns:
              latent: [n_nodes, latent_dim] float tensor, representation Z.
        """
        latent = self._encoder(x)
        return latent

    def forward(self, x):
        """Data recovery by prediction.

            Args:
              x: [num, feat_dim] float tensor.

            Returns:
              latent: [num, latent_dim] float tensor.
              output:  [num, feat_dim] float tensor, recovered data.
        """
        latent = self._encoder(x)
        return latent


class Model(nn.Module):
    def __init__(self, input_len, d_model, n_layers, heads, d_list, classes_num, dropout, recover=True):
        super().__init__()
        self.ETrans = Transformer(d_model, n_layers, heads, dropout)
        self.DTrans = Transformer(d_model, n_layers, heads, dropout)
        self.embedding_layers = set_embedding_model(d_list, d_model)
        self.re_embedding_layers = set_re_embedding_model(d_list, d_model)
        self.recover = recover

    def forward_embedding(self, x):
        view_num = len(x)
        z = [None] * view_num
        for i in range(view_num):  # encode input view to features with same dimension
            z[i] = self.embedding_layers[i](x[i])

        x_bar = [None] * view_num
        for i in range(view_num):
            x_bar[i] = self.re_embedding_layers[i](z[i])

        return x_bar, z

    def forward_transformer(self, fea, fea_idx):
        x = self.ETrans(fea, fea_idx) if self.recover else self.ETrans(fea, None)
        return x

    def forward(self, x, inc, zr=None):
        view_num = len(x)
        z = [None] * view_num
        for i in range(view_num):  # encode input view to features with same dimension
            z[i] = self.embedding_layers[i](x[i])

        # recover for transformer
        if zr is None:
            for vi in range(view_num):
                z[vi] = z[vi] * inc[:, vi].unsqueeze(1)
        else:
            for view_idx in range(view_num):  # 遍历每个视图
                view_mask = inc[:, view_idx].unsqueeze(1)  # 获取当前视图的掩码，并增加一个维度以便于广播
                invisible_mask = view_mask == 0  # 生成不可见样本的掩码
                if invisible_mask.any():  # 如果有不可见的样本
                    z[view_idx][invisible_mask.squeeze()] = zr[view_idx][invisible_mask.squeeze()]  # 使用zr更新z中不可见样本的特征

        fea = torch.stack(z, dim=1)     # .detach().clone()  # B,view,d
        # fea = fea * inc.unsqueeze(-1).expand_as(fea)
        h = self.ETrans(fea, inc) if self.recover else self.ETrans(fea, None)

        x_bar = [None] * view_num
        for i in range(view_num):
            x_bar[i] = self.re_embedding_layers[i](h[:, i])

        return z, h, x_bar

    # def forward(self, x, mask=None):
    #     view_num = len(x)
    #     for i in range(view_num):  # encode input view to features with same dimension
    #         x[i] = self.embedding_layers[i](x[i])
    #
    #     # x=self.embeddinglayers[0](x[0]).unsqueeze(1)
    #     x = torch.stack(x, dim=1)  # B,view,d
    #     x = self.ETrans(x, mask) if self.recover else self.ETrans(x, None)
    #     encX = x                                # batch * views * dim
    #     # H = torch.einsum('bvd->bd',H)
    #     if self.recover:  # Stage 1
    #         x = x.mul(mask.unsqueeze(2))
    #         x = torch.einsum('bvd->bd', x)
    #         wei = 1 / torch.sum(mask, 1)
    #         x = torch.diag(wei).mm(x)
    #     else:  # Stage 2
    #         x = torch.einsum('bvd->bd', x) / view_num
    #     H = x.detach().clone()                  # batch * dim average
    #     # ori_x = x.detach().clone()
    #     x = x.unsqueeze(1).expand(-1, view_num, -1)
    #     x = self.DTrans(x, None)
    #     decX = x                                # batch * views * dim
    #     # H[(1-mask).bool()] = x[(1-mask).bool()].clone().detach()
    #
    #     x_bar = [None] * view_num
    #     for i in range(view_num):
    #         x_bar[i] = self.re_embedding_layers[i](x[:, i])
    #
    #     # x_bar = torch.stack(x_bar,dim=1) # B,view,d
    #     # print(x_bar[0][0,:].detach().cpu().numpy().shape)
    #     return encX, decX, x_bar, H, None, None


def get_model(d_list, d_model=768, n_layers=2, heads=4, classes_num=10, dropout=0.2, device=torch.device('cuda:0'),
              load_weights=None):
    assert d_model % heads == 0
    assert dropout < 1

    # model = Transformer(input_len, output_len, d_model, n_layers, heads, dropout)
    model = Model(len(d_list), d_model, n_layers, heads, d_list, classes_num, dropout, recover=True)

    if load_weights is not None:
        print("loading pretrained weights...")
        model.load_state_dict(torch.load(load_weights)['model'])
    else:
        for p in model.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)

    model = model.to(device)

    return model
