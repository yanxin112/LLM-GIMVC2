def get_default_config(data_name):
    if data_name in ['HandWritten']:
        """The default configs."""
        return dict(
            Module=dict(
                in_dim=[240, 76, 216, 47, 64],
                trans_dim=512,
                trans_layers=1,
                trans_headers=4,
                trans_dropout=0
            ),
            Dataset=dict(
                num_sample=2000,
                num_classes=10,
                num_views=5,
                missing_rate=0.5,
                batch_size=256,
                using_tsne=True,
                knn=30,
            ),
            training=dict(
                seed=123,
                lr=1.0e-3,

                # Embedding
                epoch_em=51,
                start_graph=0,
                lambda_graph=10,

                # Transformer
                epoch_tf=10,
                batch_size_tf=256,
                knn_r=10,

                # all
                epoch_all=101,
                knn_c=30,
                lambda_gf=10,    # 0.001,
                lambda_fl=1000,
            ),
        )

    elif data_name in ['aloideep3v']:
        """The default configs."""
        return dict(
            Module=dict(
                in_dim=[2048, 4096, 2048],
                trans_dim=512,
                trans_layers=1,
                trans_headers=4,
                trans_dropout=0
            ),
            Dataset=dict(
                num_sample=10800,
                num_classes=100,
                num_views=3,
                missing_rate=0.5,
                batch_size=256,
                using_tsne=False,
                knn=30,		# 60 for 0.1 0.2    30 for other
            ),
            training=dict(
                seed=123,

                lr=1.0e-3,

                # Embedding
                epoch_em=51,
                start_graph=0,
                lambda_graph=1,

                # Transformer
                epoch_tf=10,
                batch_size_tf=256,
                knn_r=10,

                # all
                epoch_all=201,
                knn_c=60,   # 60 for 0.1 0.2    50 for other
                lambda_gf=1,  # 0.001,
                lambda_fl=10,
            ),
        )

    elif data_name in ['Caltech101-7']:
        return dict(
            Module=dict(
                in_dim=[48, 40, 254, 1984, 512, 928],
                trans_dim=512,
                trans_layers=1,
                trans_headers=4,
                trans_dropout=0
            ),
            Dataset=dict(
                num_sample=1474,
                num_classes=7,
                num_views=6,
                missing_rate=0.5,
                batch_size=512,
                using_tsne=False,
                knn=2,
            ),
            training=dict(
                seed=123,

                lr=1.0e-3,

                # Embedding
                epoch_em=51,
                start_graph=0,
                lambda_graph=1,

                # Transformer
                epoch_tf=11,    # 11 for 0.5    31 for 0.3  51 for 0.1
                batch_size_tf=256,
                knn_r=10,

                # all
                epoch_all=51,
                knn_c=15,
                lambda_gf=1,  # 0.01,  # 0.001,
                lambda_fl=1000,
            ),
        )

    elif data_name in ['Scene-15']:
        """The default configs."""
        return dict(
            Module=dict(
                in_dim=[20, 59, 40],
                trans_dim=512,
                trans_layers=1,
                trans_headers=4,
                trans_dropout=0
            ),
            Dataset=dict(
                num_sample=4485,
                num_classes=15,
                num_views=3,
                missing_rate=0.5,
                batch_size=512,
                using_tsne=False,
                knn=50,
            ),
            training=dict(
                seed=123,

                lr=1.0e-3,

                # Embedding
                epoch_em=51,
                start_graph=0,
                lambda_graph=0.1,

                # Transformer
                epoch_tf=51,
                batch_size_tf=256,
                knn_r=10,

                # all
                epoch_all=201,
                knn_c=10,
                lambda_gf=1,  # 0.001,
                lambda_fl=1000,
            ),
        )

    elif data_name in ['Fashion']:
        """The default configs."""
        return dict(
            Module=dict(
                in_dim=[784, 784, 784],
                trans_dim=512,
                trans_layers=1,
                trans_headers=4,
                trans_dropout=0
            ),
            Dataset=dict(
                num_sample=10000,
                num_classes=10,
                batch_size=512,
                num_views=3,
                missing_rate=0.5,
                using_tsne=False,
                knn=15,
            ),
            training=dict(
                seed=12,

                lr=1.0e-3,

                # Embedding
                epoch_em=51,
                start_graph=0,
                lambda_graph=0,

                # Transformer
                epoch_tf=51,
                batch_size_tf=256,
                knn_r=10,

                # all
                epoch_all=201,
                knn_c=15,
                lambda_gf=10,  # 0.001,
                lambda_fl=1000,
            ),
        )

    elif data_name in ['BDGP']:
        return dict(
            Module=dict(
                in_dim=[1750, 79],
                trans_dim=512,
                trans_layers=1,
                trans_headers=4,
                trans_dropout=0
            ),
            Dataset=dict(
                num_sample=2500,
                num_classes=5,
                num_views=2,
                missing_rate=0.5,
                batch_size=256,
                using_tsne=False,
                knn=30,
            ),
            training=dict(
                seed=123,
                lr=1.0e-3,

                # Embedding
                epoch_em=51,
                start_graph=0,
                lambda_graph=1,

                # Transformer
                epoch_tf=10,
                batch_size_tf=256,
                knn_r=10,

                # all
                epoch_all=101,
                knn_c=30,
                lambda_gf=1,
                lambda_fl=1000,
            ),
        )

    else:
        raise Exception('Undefined data_name')
