"""
SPARC DLPFC 训练与评估脚本
用于训练和评估空间转录组多模态图卷积网络
"""
from __future__ import division
from __future__ import print_function

import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')

import argparse
import random
import warnings

import numpy as np
import pandas as pd
import torch
import torch.optim as optim
import scipy.sparse as sp
import scanpy as sc
import matplotlib.pyplot as plt
from sklearn import metrics
from sklearn.cluster import KMeans
from typing import cast

from config import Config
from models import SPARC, Discriminator
from utils import (
    normalize_sparse_matrix, sparse_mx_to_torch_sparse_tensor,
    ZINB, adversarial_regularization_loss,
    create_real_embeddings,
)
from prototype_contrastive import (
    PrototypeManager, multi_modal_prototype_contrastive_loss
)

warnings.filterwarnings("ignore")

# ---- 数值稳定辅助函数 ----
def _sanitize(t: torch.Tensor, name: str):
    if t is None:
        return t
    if torch.isnan(t).any() or torch.isinf(t).any():
        n_nan = torch.isnan(t).sum().item()
        n_inf = torch.isinf(t).sum().item()
        print(f"[SANITIZE] Detected NaN/Inf in {name}: NaN={n_nan} Inf={n_inf}; replacing with zeros")
        t = torch.nan_to_num(t, nan=0.0, posinf=0.0, neginf=0.0)
    return t

def resolve_device(config: Config) -> torch.device:
    """Resolve the torch device based on availability and the configured gpu_id."""
    if torch.cuda.is_available():
        try:
            requested = max(0, int(getattr(config, 'gpu_id', 0)))
        except (TypeError, ValueError):
            requested = 0
        device_count = torch.cuda.device_count()
        if device_count and requested < device_count:
            return torch.device(f"cuda:{requested}")
        return torch.device("cuda")
    return torch.device("cpu")

def load_data(dataset, config, run_path="./"):
    """
    加载预处理的数据
    
    Args:
        dataset: 数据集名称
        config: 配置对象
        run_path: 本次运行的根目录
        
    Returns:
        加载的数据元组
    """
    print(f"Loading data for dataset: {dataset} from {run_path}")
    path = os.path.join(run_path, f"generate_data/DLPFC/{dataset}/SPARC.h5ad")
    from DLPFC_generate_data import DATASETS, validate_preprocessed_cache

    if dataset not in DATASETS:
        raise ValueError(f"Unknown DLPFC slice: {dataset}")
    validate_preprocessed_cache(
        path,
        dataset=dataset,
        config=config,
        dataset_seed=int(config.seed) + DATASETS.index(dataset),
    )
    adata = sc.read_h5ad(path)
    
    # 提取基本数据
    features = torch.FloatTensor(adata.X)
    labels = adata.obs['ground']
    fadj_raw = adata.obsm.get('fadj')
    sadj_raw = adata.obsm.get('sadj')
    if fadj_raw is None or sadj_raw is None:
        raise KeyError("Expected 'fadj' and 'sadj' in adata.obsm")
    fadj = cast(sp.spmatrix, fadj_raw)
    sadj = cast(sp.spmatrix, sadj_raw)
    
    # 标准化邻接矩阵
    nfadj = normalize_sparse_matrix(fadj + sp.eye(fadj.shape[0]))
    nfadj = sparse_mx_to_torch_sparse_tensor(nfadj)
    nsadj = normalize_sparse_matrix(sadj + sp.eye(sadj.shape[0]))
    nsadj = sparse_mx_to_torch_sparse_tensor(nsadj)
    
    print("Data loading completed")
    return adata, features, labels, nfadj, nsadj




def forward_pass(model, features, sadj, fadj):
    """Run the image-free SPARC model."""
    return model(features, sadj, fadj)


def compute_losses(emb, pi, disp, mean, features, contrastive_outputs, config,
                  prototype_manager: PrototypeManager):
    """Compute the reconstruction and prototype-contrastive losses."""
    losses = {'zinb': ZINB(pi, theta=disp, ridge_lambda=0).loss(features, mean, mean=True)}
    contrastive_details = {}

    proto_loss, proto_pair_details = multi_modal_prototype_contrastive_loss(
        contrastive_outputs,
        prototypes=prototype_manager(),
        temperature=config.proto_temperature,
        sinkhorn_iters=config.sinkhorn_iters,
        sinkhorn_epsilon=config.sinkhorn_epsilon
    )
    losses['proto_contrastive'] = proto_loss
    for k, v in proto_pair_details.items():
        contrastive_details[f'proto_{k}'] = v
    
    return losses, contrastive_details


def train_discriminator(discriminator, disc_optimizer, model, features, sadj, fadj,
                       config, emb):
    """
    训练判别器
    
    Returns:
        判别器损失
    """
    discriminator.train()
    model.eval()
    
    disc_optimizer.zero_grad()
    
    # 重新计算嵌入（不计算梯度）
    with torch.no_grad():
        emb_detached, *_ = forward_pass(model, features, sadj, fadj)
    emb_detached = _sanitize(emb_detached, 'emb_detached(discriminator)')
    
    # 创建真实嵌入（包含三模态信息）
    real_emb = create_real_embeddings(
        features, sadj, fadj, emb.device, emb.size(1),
        seed=config.seed, noise_std=0.0, deterministic=True
    )
    
    # 计算判别器损失
    disc_loss_value, _ = adversarial_regularization_loss(discriminator, real_emb, emb_detached, emb.device)
    disc_loss_value.backward()
    disc_optimizer.step()
    
    return disc_loss_value


def train_generator(model, optimizer, discriminator, features, sadj, fadj,
                   config, real_emb,
                   prototype_manager: PrototypeManager):
    """
    训练生成器（主模型）
    
    Args:
        include_structure_loss: 是否包含结构保持损失
    
    Returns:
        生成器相关的损失和输出
    """
    model.train()
    discriminator.eval()
    
    optimizer.zero_grad()
    
    emb, pi, disp, mean, contrastive_outputs, att_weights = forward_pass(model, features, sadj, fadj)

    losses, contrastive_details = compute_losses(
        emb, pi, disp, mean, features, contrastive_outputs, config,
        prototype_manager=prototype_manager
    )
    
    # 计算生成器的对抗损失
    _, gen_loss = adversarial_regularization_loss(discriminator, real_emb, emb, emb.device)
    emb = _sanitize(emb, 'emb(generator)')
    
    # 总损失

    total_loss = (config.alpha * losses['zinb'] +
                  config.gamma * gen_loss +
                  config.lambda_proto_contrastive * losses['proto_contrastive'])
    
    total_loss.backward()
    optimizer.step()
    
    return emb, mean, losses, gen_loss, total_loss, contrastive_details, att_weights


def train_one_epoch(prototype_manager: PrototypeManager):
    """
    训练一个完整的epoch，包含判别器和生成器的训练。
    """
    # 1. 训练判别器
    # 前向传播以获取当前嵌入用于判别器训练
    with torch.no_grad():
        emb_for_disc, *_ = forward_pass(model, features, sadj, fadj)
    
    disc_loss = train_discriminator(
        discriminator, disc_optimizer, model, features, sadj, fadj,
        config, emb_for_disc
    )

    # 2. 训练生成器 (主模型)
    # 创建真实嵌入
    device = features.device if isinstance(features, torch.Tensor) else torch.device('cpu')
    real_emb = create_real_embeddings(
        features, sadj, fadj, device, config.nhid2,
        seed=config.seed, noise_std=0.0, deterministic=True
    )
    
    emb, mean, losses, gen_loss, total_loss, contrastive_details, att_weights = train_generator(
        model, optimizer, discriminator, features, sadj, fadj,
        config, real_emb,
        prototype_manager=prototype_manager
    )
    
    # 转换为numpy数组
    emb_np = pd.DataFrame(emb.cpu().detach().numpy()).fillna(0).values
    mean_np = pd.DataFrame(mean.cpu().detach().numpy()).fillna(0).values
    
    return (emb, emb_np, mean_np, losses['zinb'], total_loss, disc_loss,
            gen_loss, contrastive_details, att_weights)


def setup_seed(config):
    """
    设置随机种子以保证实验可重复性
    
    Args:
        config: 配置对象
    """
    random.seed(config.seed)
    np.random.seed(config.seed)
    torch.manual_seed(config.seed)
    os.environ['PYTHONHASHSEED'] = str(config.seed)
    
    if torch.cuda.is_available():  # 默认启用CUDA（如果可用）
        torch.cuda.manual_seed(config.seed)
        torch.cuda.manual_seed_all(config.seed)
        # 为确定性结果，禁用 benchmark，启用 deterministic
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        torch.use_deterministic_algorithms(True, warn_only=True)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False


def setup_model_and_optimizer(config):
    """
    设置模型和优化器
    
    Args:
        config: 配置对象

    Returns:
        模型、判别器、优化器元组
    """
    print("Using image-free SPARC")
    model = SPARC(
        nfeat=config.fdim,
        nhid1=config.nhid1,
        nhid2=config.nhid2,
        dropout=config.dropout,
    )
    
    # 创建判别器
    discriminator = Discriminator(nhid2=config.nhid2, dropout=config.dropout)
    
    # 设置优化器
    optimizer = optim.Adam(model.parameters(), lr=config.lr, weight_decay=config.weight_decay)
    disc_optimizer = optim.Adam(discriminator.parameters(), lr=config.lr * 0.1, weight_decay=config.weight_decay)
    
    # 原型对比使用 nhid2 作为原型嵌入维度。
    prototype_manager = PrototypeManager(config.num_prototypes, config.nhid2, normalize=True)
    optimizer.add_param_group({'params': prototype_manager.parameters(), 'lr': config.lr})

    return model, discriminator, optimizer, disc_optimizer, prototype_manager


def move_to_device(device: torch.device, *tensors):
    """Move tensors to the requested device if possible."""
    moved = []
    for tensor in tensors:
        if tensor is None:
            moved.append(None)
        elif hasattr(tensor, "to"):
            moved.append(tensor.to(device))
        else:
            moved.append(tensor)
    return moved


def print_loss_info(dataset, epoch, losses, gen_loss, disc_loss, total_loss,
                   ari_res, contrastive_details, config):
    """
    打印损失信息
    """
    # 判别器损失
    disc_str = f"Disc_loss={disc_loss:.2f}"

    # 生成器损失
    gen_str = f"Gen_loss={total_loss:.2f} (zinb={losses['zinb']:.2f}, adv={gen_loss:.2f}"
    if contrastive_details:
        for key, value in contrastive_details.items():
            gen_str += f", {key}={value:.3f}"
    gen_str += ")"

    print(f"{dataset} epoch: {epoch} {disc_str} {gen_str} ARI = {ari_res:.4f}")


def save_results(adata, dataset, savepath, idx_max, emb_max, mean_max, ari_max, nmi_best=None, att_max=None, prototypes=None):
    """
    保存结果和可视化
    """
    title = f'SPARC: ARI={ari_max:.2f}'
    if nmi_best is not None:
        title += f' NMI={nmi_best:.2f}'
    adata.obs['idx'] = idx_max.astype(str)
    adata.obsm['emb'] = emb_max
    adata.obsm['mean'] = mean_max
    if att_max is not None:
        if att_max.ndim == 3 and att_max.shape[2] == 1:
            att_max = att_max.squeeze(2)
        adata.obsm['attention'] = att_max
        pd.DataFrame(att_max, columns=['Spatial_Attention', 'Feature_Attention']).to_csv(os.path.join(savepath, 'SPARC_attention.csv'))

    if prototypes is not None:
        pd.DataFrame(prototypes).to_csv(os.path.join(savepath, 'SPARC_prototypes.csv'))

    # 空间聚类可视化
    sc.pl.spatial(adata, img_key="hires", color=['idx'], title=title, show=False)
    plt.savefig(os.path.join(savepath, 'SPARC.jpg'), bbox_inches='tight', dpi=600)
    plt.show()

    # UMAP可视化
    sc.pp.neighbors(adata, use_rep='mean')
    sc.tl.umap(adata)
    plt.rcParams["figure.figsize"] = (3, 3)

    # 绘制纯UMAP图
    sc.pl.umap(adata, color=['idx'], title=title, show=False, size=20)
    plt.savefig(os.path.join(savepath, 'SPARC_umap_pure.jpg'), bbox_inches='tight', dpi=600)
    plt.close()

    # PAGA对比图
    sc.tl.paga(adata, groups='idx')
    sc.pl.paga_compare(adata, legend_fontsize=10, frameon=False, size=20,
                      title=title, legend_fontoutline=2, show=False)
    plt.savefig(os.path.join(savepath, 'SPARC_umap_mean.jpg'), bbox_inches='tight', dpi=600)
    plt.show()

    # 保存数据
    pd.DataFrame(emb_max).to_csv(os.path.join(savepath, 'SPARC_emb.csv'))
    pd.DataFrame(idx_max).to_csv(os.path.join(savepath, 'SPARC_idx.csv'))

    adata.layers['X'] = adata.X
    adata.layers['mean'] = mean_max
    adata.uns['model_name'] = SPARC.__name__

    # 移除不可序列化的对象
    if 'image_pca_reducer' in adata.uns:
        del adata.uns['image_pca_reducer']

    adata.write(os.path.join(savepath, 'SPARC.h5ad'))


def process_single_dataset(
    dataset,
    config_file,
    run_path="./",
    *,
    seed: int | None = None,
    epochs: int | None = None,
    kmeans_n_init: int | str = "auto",
    save_outputs: bool = True,
    output_root: str | None = None,
    checkpoint_selection: str = "best_ari",
    gamma: float | None = None,
    lambda_proto: float | None = None,
    num_prototypes: int | None = None,
    gpu_id: int | None = None,
):
    """
    处理单个数据集

    Args:
        dataset: 数据集名称
        config_file: 配置文件路径
        run_path: 本次运行的根目录

    Returns:
        ARI结果字典。``checkpoint_selection`` can be ``best_ari`` (legacy
        behavior) or ``last`` (label-independent checkpoint selection).
    """
    global features, sadj, fadj
    global model, discriminator, optimizer, disc_optimizer, config, prototype_manager

    print(f"Processing dataset: {dataset}")

    # 先读取配置并设置随机种子，保证之后的所有随机行为可复现
    # Cache preprocessing is tied to the seed stored in the release config,
    # while model fitting deliberately varies ``config.seed`` across runs.
    # Keep a pristine config for cache-contract validation so training seed
    # 101, for example, does not incorrectly demand a cache preprocessed with
    # seed 101 instead of the configured preprocessing seed.
    preprocess_config = Config(config_file)
    config = Config(config_file)
    if seed is not None:
        config.seed = int(seed)
    if epochs is not None:
        if epochs < 1:
            raise ValueError("epochs must be at least 1")
        config.epochs = int(epochs)
    else:
        # Preserve the historic command-line behavior: train_DLPFC.py treated
        # the configured value as the last zero-based epoch and thus trained
        # one additional epoch.  Supplementary callers pass an explicit count.
        config.epochs = config.epochs + 1
    if gamma is not None:
        config.gamma = float(gamma)
    if lambda_proto is not None:
        config.lambda_proto_contrastive = float(lambda_proto)
    if num_prototypes is not None:
        config.num_prototypes = int(num_prototypes)
    if gpu_id is not None:
        config.gpu_id = int(gpu_id)
    if checkpoint_selection not in {"best_ari", "last"}:
        raise ValueError("checkpoint_selection must be 'best_ari' or 'last'")
    setup_seed(config)

    # 加载数据（在设种子之后）
    adata, features, labels, fadj, sadj = load_data(
        dataset, preprocess_config, run_path
    )
    print(adata)

    # 设置保存路径
    plt.rcParams["figure.figsize"] = (3, 3)
    if output_root is None:
        savepath = os.path.join(run_path, f'result/DLPFC/DLPFC/{dataset}/')
    else:
        savepath = os.path.join(output_root, str(dataset))
    if save_outputs:
        os.makedirs(savepath, exist_ok=True)

    # 显示原始标注
    if save_outputs:
        title = f"Manual annotation (slice #{dataset})"
        sc.pl.spatial(adata, img_key="hires", color=['ground_truth'], title=title, show=False)
        plt.savefig(os.path.join(savepath, 'Manual Annotation.jpg'), bbox_inches='tight', dpi=600)
        plt.close()

    # 初始化配置（已在上方创建）
    device = resolve_device(config)
    if device.type == 'cuda':
        torch.cuda.set_device(device.index if device.index is not None else 0)
    print(f"Device resolved to: {device}")

    # 处理标签
    _, ground = np.unique(np.array(labels, dtype=str), return_inverse=True)
    ground = torch.LongTensor(ground)
    class_count = int(len(ground.unique()))
    cluster_count = max(class_count, 1)
    setattr(config, "n", len(ground))
    setattr(config, "class_num", cluster_count)

    # 移动数据到GPU
    features, sadj, fadj = move_to_device(device, features, sadj, fadj)

    # 设置模型和优化器
    model, discriminator, optimizer, disc_optimizer, prototype_manager = setup_model_and_optimizer(config)
    model.to(device)
    discriminator.to(device)
    prototype_manager.to(device)
        
    print(f"{dataset} lr: {config.lr}, alpha: {config.alpha}, gamma: {config.gamma}")
    
    print(f"Training strategy: Single-stage training, Total epochs: {config.epochs}")
    print(f"Loss weights - All fixed or dynamically handled within model.")

    # 训练循环
    epoch_max = 0
    ari_max = -np.inf
    nmi_at_best = None
    idx_max = []
    mean_max = []
    emb_max = []
    att_max = None

    for epoch in range(config.epochs):
        print(f"[Training Stage] Epoch {epoch + 1}/{config.epochs}")

        (emb_tensor, emb, mean, zinb_loss, total_loss, disc_loss, gen_loss,
         contrastive_details, att_weights) = train_one_epoch(prototype_manager=prototype_manager)
        
        # 构建损失字典
        losses = {
            'zinb': zinb_loss,
        }
        
        # The label-independent ``last`` protocol only needs a clustering
        # evaluation for the final checkpoint.  Avoiding repeated K-means
        # fits makes multi-seed supplementary runs substantially faster while
        # leaving the selected checkpoint and all reported metrics unchanged.
        if checkpoint_selection == "last" and epoch != config.epochs - 1:
            continue

        # 聚类评估
        kmeans = KMeans(
            n_clusters=cluster_count,
            random_state=config.seed,
            n_init=kmeans_n_init,
        ).fit(emb)
        idx = kmeans.labels_
        ari_res = metrics.adjusted_rand_score(labels, idx)
        # 计算 NMI（与当前聚类结果对应）
        try:
            nmi_res = metrics.normalized_mutual_info_score(labels, idx, average_method='arithmetic')
        except TypeError:
            # 兼容旧版 sklearn（无 average_method 参数）
            nmi_res = metrics.normalized_mutual_info_score(labels, idx)
        
        # 打印损失信息
        print_loss_info(dataset, epoch, losses, gen_loss, disc_loss, 
                       total_loss, ari_res, contrastive_details, config)
        
        # 更新最佳结果
        if checkpoint_selection == "best_ari" and ari_res > ari_max:
            ari_max = ari_res
            epoch_max = epoch
            idx_max = idx
            mean_max = mean
            emb_max = emb
            nmi_at_best = nmi_res
            att_max = att_weights.detach().cpu().numpy() if att_weights is not None else None

        if checkpoint_selection == "last":
            ari_max = ari_res
            epoch_max = epoch
            idx_max = idx
            mean_max = mean
            emb_max = emb
            nmi_at_best = nmi_res
            att_max = att_weights.detach().cpu().numpy() if att_weights is not None else None

    print(f"{dataset} Best ARI: {ari_max:.4f} at epoch {epoch_max}")
    if nmi_at_best is not None:
        print(f"{dataset} NMI at best ARI epoch: {nmi_at_best:.4f}")
    print(f"Training completed: Single-stage training finished after {config.epochs} epochs.")

    print(f"{dataset} Best ARI: {ari_max:.4f}")
    if nmi_at_best is not None:
        print(f"{dataset} Best NMI (at best ARI): {nmi_at_best:.4f}")
    
    # 保存结果
    prototypes = prototype_manager().detach().cpu().numpy()
        
    if save_outputs:
        save_results(adata, dataset, savepath, idx_max, emb_max, mean_max, ari_max, nmi_at_best, att_max, prototypes)
    
    return {
        'Model_Name': SPARC.__name__,
        'Dataset': dataset,
        'ARI_Score': ari_max,
        'NMI_Score': nmi_at_best if nmi_at_best is not None else np.nan,
        'Best_Epoch': epoch_max,
        'Seed': config.seed,
        'Condition': 'full',
        'Embedding': emb_max,
        'Manual_Labels': np.asarray(adata.obs['ground_truth'].astype(str)),
        'Checkpoint_Selection': checkpoint_selection,
    }


def main():
    """Independent DLPFC CLI; no HBC/MBA data or results are required."""
    import json
    from datetime import datetime
    from pathlib import Path
    from DLPFC_generate_data import DATASETS

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="config/DLPFC.ini")
    parser.add_argument("--datasets", default=",".join(DATASETS))
    parser.add_argument("--run-path", default=".", help="Root containing generate_data/DLPFC")
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--epochs", type=int, help="Exact count; otherwise legacy INI epochs + 1")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--gpu-id", type=int)
    parser.add_argument("--checkpoint-selection", choices=("best_ari", "last"), default="best_ari")
    parser.add_argument("--kmeans-n-init", default="auto")
    parser.add_argument("--no-plots", action="store_true", help="Still save metrics and selected embeddings")
    args = parser.parse_args()
    datasets = [item.strip() for item in args.datasets.split(",")]
    if not datasets or len(set(datasets)) != len(datasets) or set(datasets) - set(DATASETS):
        parser.error("--datasets must contain unique known DLPFC slice IDs")
    n_init = args.kmeans_n_init if args.kmeans_n_init == "auto" else int(args.kmeans_n_init)
    if n_init != "auto" and n_init < 1:
        parser.error("--kmeans-n-init must be auto or a positive integer")
    cfg = Config(args.config)
    output = Path(args.output_dir or (
        Path("result/DLPFC") / datetime.now().strftime("%Y%m%d-%H%M%S-%f")))
    output.mkdir(parents=True, exist_ok=False)
    metadata = dict(model_name=SPARC.__name__, config_file=str(Path(args.config).resolve()),
                    config_snapshot=Path(args.config).read_text(), datasets=datasets,
                    seed=cfg.seed if args.seed is None else args.seed,
                    epochs=cfg.epochs + 1 if args.epochs is None else args.epochs,
                    checkpoint_selection=args.checkpoint_selection,
                    kmeans_n_init=n_init, run_path=str(Path(args.run_path).resolve()))
    (output / "run_metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    rows = []
    for dataset in datasets:
        result = process_single_dataset(
            dataset, args.config, args.run_path, seed=args.seed,
            epochs=args.epochs, gpu_id=args.gpu_id,
            checkpoint_selection=args.checkpoint_selection, kmeans_n_init=n_init,
            save_outputs=not args.no_plots, output_root=str(output))
        destination = output / dataset
        destination.mkdir(exist_ok=True)
        np.savez_compressed(destination / "selected_outputs.npz",
                            embedding=result.pop("Embedding"),
                            manual_labels=result.pop("Manual_Labels").astype(str))
        result["Epochs"] = metadata["epochs"]
        rows.append(result)
        temporary = output / "metrics.csv.tmp"
        pd.DataFrame(rows).to_csv(temporary, index=False)
        temporary.replace(output / "metrics.csv")
    print(pd.DataFrame(rows).to_string(index=False))
    print(f"Saved results: {output}")


if __name__ == "__main__":
    main()
