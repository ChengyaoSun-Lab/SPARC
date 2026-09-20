import configparser
import os


class Config(object):
    """配置加载类

    从 INI 文件读取参数；缺省使用内置默认值。
    实例级对比学习与单独 contrastive_dim 参数已移除；原型对比直接使用 nhid2 作为嵌入维度。
    """

    def __init__(self, config_file: str):
        conf = configparser.ConfigParser()
        if not conf.read(config_file, encoding='utf-8'):
            raise FileNotFoundError(f"Configuration file not found: {config_file}")

        self.config_file = os.path.abspath(config_file)

        # -------- Data settings --------
        self.fdim = conf.getint("Data_Setting", "fdim")
        self.hvg_ratio = conf.getfloat("Data_Setting", "hvg_ratio") if conf.has_option("Data_Setting", "hvg_ratio") else 0.7
        self.svg_ratio = conf.getfloat("Data_Setting", "svg_ratio") if conf.has_option("Data_Setting", "svg_ratio") else 0.5
        self.combine_method = conf.get("Data_Setting", "combine_method") if conf.has_option("Data_Setting", "combine_method") else "union"
        self.svg_method = conf.get("Data_Setting", "svg_method") if conf.has_option("Data_Setting", "svg_method") else "auto"
        self.hvg_weight = conf.getfloat("Data_Setting", "hvg_weight") if conf.has_option("Data_Setting", "hvg_weight") else 0.5
        self.svg_weight = conf.getfloat("Data_Setting", "svg_weight") if conf.has_option("Data_Setting", "svg_weight") else 0.5

        # -------- Core model / optimization --------
        self.k = conf.getint("Model_Setup", "k")
        self.radius = conf.getint("Model_Setup", "radius")
        self.seed = conf.getint("Model_Setup", "seed")
        self.lr = conf.getfloat("Model_Setup", "lr")
        self.weight_decay = conf.getfloat("Model_Setup", "weight_decay")
        self.nhid1 = conf.getint("Model_Setup", "nhid1")
        self.nhid2 = conf.getint("Model_Setup", "nhid2")
        self.dropout = conf.getfloat("Model_Setup", "dropout")
        self.epochs = conf.getint("Model_Setup", "epochs")
        self.alpha = conf.getfloat("Model_Setup", "alpha")
        self.gamma = conf.getfloat("Model_Setup", "gamma")

        # -------- Contrastive (fully removed) --------
        # 不再单独维护 contrastive_dim；原型对比使用 nhid2。

        # -------- Prototype contrastive --------
        self.num_prototypes = conf.getint("Model_Setup", "num_prototypes") if conf.has_option("Model_Setup", "num_prototypes") else 50
        self.lambda_proto_contrastive = conf.getfloat("Model_Setup", "lambda_proto_contrastive") if conf.has_option("Model_Setup", "lambda_proto_contrastive") else 0.1
        self.proto_temperature = conf.getfloat("Model_Setup", "proto_temperature") if conf.has_option("Model_Setup", "proto_temperature") else 0.1
        self.sinkhorn_iters = conf.getint("Model_Setup", "sinkhorn_iters") if conf.has_option("Model_Setup", "sinkhorn_iters") else 3
        self.sinkhorn_epsilon = conf.getfloat("Model_Setup", "sinkhorn_epsilon") if conf.has_option("Model_Setup", "sinkhorn_epsilon") else 0.05

        # -------- Device / misc --------
        self.gpu_id = conf.getint("Model_Setup", "gpu_id") if conf.has_option("Model_Setup", "gpu_id") else 0
        # 已移除: model_specific_lr_scale, feature_extraction_layers (不再使用)

        # derived / runtime placeholders
        self.n = None
        self.class_num = None
