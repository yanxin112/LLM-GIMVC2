import copy

import numpy as np
import torch

import evaluation
from datasets import get_loader, get_transformer_loader2
from model import get_model
from loss import TransformerLoss
from util import compute_knn_graphs, plot_tsne, getMvKNNGraph, average_similarity, knn_numpy, \
    recover_missing_expressions


class RunModule:
    def __init__(self, config, device):
        self.cfg = config
        self.device = device

        # get data
        self.loader, self.features, self.labels, self.inc_idx, self.masked_x = get_loader(self.cfg, self.device)

        self.model_path = "./pretrain/" + self.cfg['Dataset']["name"]

    def pretrain_embedding(self):
        epochs = self.cfg['training']['epoch_em']
        lambda_graph = self.cfg['training']['lambda_graph']
        start_graph = self.cfg['training']['start_graph']  # param for contrastive
        num_views = self.cfg['Dataset']['num_views']
        print_num = self.cfg['print_num']

        loader = self.loader
        all_x = [torch.from_numpy(x).to(self.device) for x in self.features]

        # get model
        module = get_model(self.cfg['Module']['in_dim'], d_model=self.cfg['Module']['trans_dim'],
                           n_layers=self.cfg['Module']['trans_layers'], heads=self.cfg['Module']['trans_headers'],
                           classes_num=self.cfg['Dataset']['num_classes'], dropout=self.cfg['Module']['trans_dropout'],
                           device=self.device)
        loss_model = TransformerLoss()
        optimizer = torch.optim.Adam(module.parameters(), lr=self.cfg['training']['lr'])

        # construct graph
        z_all = torch.ones((self.cfg['Dataset']['num_views'], self.cfg['Dataset']['num_sample'],
                            self.cfg['Module']['trans_dim'])).to(self.device)
        if self.cfg['Dataset']['using_tsne'] is False:
            all_graph = torch.tensor(compute_knn_graphs(self.masked_x, self.inc_idx, k=self.cfg['Dataset']['knn']),
                                     device=self.device, dtype=torch.float32)
        else:
            emb_x = [plot_tsne(fea, self.labels, False) for fea in self.masked_x]
            all_graph = torch.tensor(compute_knn_graphs(emb_x, self.inc_idx, k=self.cfg['Dataset']['knn']),
                                     device=self.device, dtype=torch.float32)

        module.train()
        for epoch in range(epochs):
            for x_list, inc, idx in loader:
                x_bar, z = module.forward_embedding(copy.deepcopy(x_list))

                mse_loss = loss_model.weighted_wmse_loss(x_bar, x_list, inc)
                graph_loss = 0
                if epoch > start_graph:
                    graph_loss = loss_model.graph_loss(all_graph[:, idx], z, z_all)
                loss = mse_loss + graph_loss * lambda_graph

                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

                # fill enc_x_all
                for v in range(num_views):
                    z_all[v][idx] = z[v].detach().clone()

        # save model
        torch.save({'model': module.state_dict()}, self.model_path + '_EM.pth')

    def pretrain_transformer(self):
        epochs = self.cfg['training']['epoch_tf']
        print_num = self.cfg['print_num']
        knn_r = self.cfg['training']['knn_r']
        num_views = self.cfg['Dataset']['num_views']

        # get data
        all_x = [torch.from_numpy(x).to(self.device) for x in self.features]

        # get model
        module = get_model(self.cfg['Module']['in_dim'], d_model=self.cfg['Module']['trans_dim'],
                           n_layers=self.cfg['Module']['trans_layers'], heads=self.cfg['Module']['trans_headers'],
                           classes_num=self.cfg['Dataset']['num_classes'], dropout=self.cfg['Module']['trans_dropout'],
                           device=self.device, load_weights=self.model_path + '_EM.pth')
        loss_model = TransformerLoss()
        optimizer = torch.optim.Adam(module.parameters(), lr=self.cfg['training']['lr'])

        # construct graph
        with torch.no_grad():
            module.eval()
            _, z = module.forward_embedding(copy.deepcopy(all_x))

            # for evaluate
            all_z = torch.stack(z, dim=1).to(self.device)
            all_inc = torch.from_numpy(self.inc_idx).to(self.device)
            all_z = all_z * all_inc.unsqueeze(-1).expand_as(all_z)

        data_loader_tf = get_transformer_loader2([all_z[:, i].cpu().numpy() for i in range(num_views)],
                                                 all_inc, self.cfg['training']['batch_size_tf'], self.device)
        module.train()
        for epoch in range(epochs):
            for mask_fea, fea, in_mask, out_mask, idx in data_loader_tf:
                fea_pre = module.forward_transformer(mask_fea, in_mask)
                fea_bar = module.forward_transformer(fea, out_mask)

                loss = loss_model.weighted_wmse_loss(fea_pre, fea, out_mask) + loss_model.weighted_wmse_loss(fea_bar, fea, out_mask)

                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

        # save model
        torch.save({'model': module.state_dict()}, self.model_path + '_TF.pth')

    def train(self):
        epochs = self.cfg['training']['epoch_all']
        lambda_graph = self.cfg['training']['lambda_gf']
        lambda_fl = self.cfg['training']['lambda_fl']
        num_views = self.cfg['Dataset']['num_views']
        print_num = self.cfg['print_num']
        knn_r = self.cfg['training']['knn_r']

        # get data
        masked_x = [torch.from_numpy(x).to(self.device) for x in self.masked_x]

        # get model
        module = get_model(self.cfg['Module']['in_dim'], d_model=self.cfg['Module']['trans_dim'],
                           n_layers=self.cfg['Module']['trans_layers'], heads=self.cfg['Module']['trans_headers'],
                           classes_num=self.cfg['Dataset']['num_classes'], dropout=self.cfg['Module']['trans_dropout'],
                           device=self.device, load_weights=self.model_path + '_TF.pth')
        loss_model = TransformerLoss()
        optimizer = torch.optim.Adam(module.parameters(), lr=self.cfg['training']['lr'])

        with torch.no_grad():
            module.eval()
            all_inc = torch.from_numpy(self.inc_idx).to(self.device)
            all_z, all_h, _ = module(copy.deepcopy(masked_x), all_inc)

        # adjust input tensor for transformer
        if self.cfg['Dataset']['using_tsne'] is False:
            g_f = compute_knn_graphs(self.masked_x, self.inc_idx, k=knn_r)
        else:
            emb_x = [plot_tsne(fea, self.labels, False) for fea in self.masked_x]
            g_f = compute_knn_graphs(emb_x, self.inc_idx, k=knn_r)
        g_z = compute_knn_graphs([z.cpu().numpy() for z in all_z], self.inc_idx, k=knn_r)
        g_h = getMvKNNGraph([all_h[:, i].cpu().numpy() for i in range(num_views)], k=knn_r)
        g_h = [g_h[i] for i in range(num_views)]
        g_tar = average_similarity(g_f, self.inc_idx) + average_similarity(g_z, self.inc_idx) + average_similarity(g_h, np.ones_like(self.inc_idx))
        g_tar = knn_numpy(g_tar, knn_r)
        z_recov = recover_missing_expressions(g_tar, [z.cpu().numpy() for z in all_z], self.inc_idx)

        if self.cfg['Dataset']['using_tsne'] is False:
            all_graph = torch.tensor(compute_knn_graphs(z_recov, np.ones_like(self.inc_idx), k=self.cfg['training']['knn_c']),
                                     device=self.device, dtype=torch.float32)
        else:
            emb_x = [plot_tsne(fea, self.labels, False) for fea in z_recov]
            all_graph = torch.tensor(compute_knn_graphs(emb_x, np.ones_like(self.inc_idx), k=self.cfg['training']['knn_c']),
                                     device=self.device, dtype=torch.float32)

        # z_recov = torch.stack([torch.from_numpy(zr).to(self.device) for zr in z_recov], dim=1)
        z_recov = all_h
        # emd = torch.stack(z_recov).mean(dim=0).detach().cpu().numpy()
        # res = evaluation.clustering([emd], self.labels)
        # print('pretrain' + ': kmeans on H' + str(res['kmeans']) + "\033[0m")

        module.train()
        for epoch in range(epochs):
            for x_list, inc, idx in self.loader:
                # zri = [zr[idx] for zr in z_recov]
                z, h, x_bar = module(copy.deepcopy(x_list), inc, None)

                mse_loss = loss_model.weighted_wmse_loss(x_bar, x_list, inc)
                feature_loss = loss_model.weighted_wmse_loss(h, z_recov[idx], torch.ones_like(inc))
                graph_loss = loss_model.graph_loss(all_graph[:, idx], h.transpose(0, 1), all_h.transpose(0, 1))
                loss = mse_loss + lambda_fl * (feature_loss + lambda_graph * graph_loss)

                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

                # fill enc_x_all
                # for v in range(num_views):
                #     all_h[idx][v] = h[:][v].detach().clone()
                # print(loss.item())

            # perform clustering
            if epoch % print_num == 0:
                with torch.no_grad():
                    module.eval()

                    _, h, x_out = module(copy.deepcopy(masked_x), all_inc)
                    emd = h.mean(dim=1).detach().cpu().numpy()
                    res = evaluation.clustering([emd], self.labels)
                    print(str(epoch) + ': kmeans on H' + str(res['kmeans']) + "\033[0m")

                    module.train()
