import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch
import torch.nn.functional as F
from sklearn.neighbors import kneighbors_graph, NearestNeighbors


def adversarial_regularization_loss(discriminator, real_emb, fake_emb, device):
    """
    对抗性正则化损失函数
    
    参数:
        discriminator: 判别器网络
        real_emb: 真实的嵌入向量（从特征或空间图中获得）
        fake_emb: 生成的嵌入向量（模型输出的嵌入）
        device: 设备（cuda或cpu）
    
    返回:
        disc_loss: 判别器损失
        gen_loss: 生成器损失
    """
    try:
        # 确保输入在正确的设备上
        real_emb = real_emb.to(device)
        fake_emb = fake_emb.to(device)
        
        # 验证输入
        # 数值检查 & 软修复
        def _check_and_fix(name, tensor):
            if torch.isnan(tensor).any() or torch.isinf(tensor).any():
                n_nan = torch.isnan(tensor).sum().item()
                n_inf = torch.isinf(tensor).sum().item()
                print(f"[ADV SANITIZE] {name} contains NaN/Inf (NaN={n_nan}, Inf={n_inf}) -> replacing with zeros")
                tensor = torch.nan_to_num(tensor, nan=0.0, posinf=0.0, neginf=0.0)
            return tensor
        real_emb = _check_and_fix('real_emb', real_emb)
        fake_emb = _check_and_fix('fake_emb', fake_emb)
        
        # 确保批次大小一致
        if real_emb.size(0) != fake_emb.size(0):
            raise ValueError("Batch size mismatch between real and fake embeddings")
        
        # 确保特征维度一致
        if real_emb.size(1) != fake_emb.size(1):
            raise ValueError("Feature dimension mismatch between real and fake embeddings")
        
        batch_size = real_emb.size(0)
        
        # 创建标签，添加标签平滑以提高稳定性
        real_labels = torch.ones(batch_size, 1, device=device, dtype=torch.float32) * 0.9  # 标签平滑
        fake_labels = torch.zeros(batch_size, 1, device=device, dtype=torch.float32) + 0.1  # 标签平滑
        
        # 计算判别器对真实样本的预测
        real_pred = discriminator(real_emb)
        
        # 确保预测输出在有效范围内
        real_pred = torch.clamp(real_pred, min=1e-7, max=1.0 - 1e-7)
        
        real_loss = F.binary_cross_entropy(real_pred, real_labels)
        
        # 计算判别器对生成样本的预测
        fake_pred = discriminator(fake_emb)
        
        # 确保预测输出在有效范围内
        fake_pred = torch.clamp(fake_pred, min=1e-7, max=1.0 - 1e-7)
        
        fake_loss = F.binary_cross_entropy(fake_pred, fake_labels)
        
        # 判别器总损失
        disc_loss = (real_loss + fake_loss) / 2
        
        # 生成器损失（试图欺骗判别器）- 复用fake_pred避免重复计算
        gen_loss = F.binary_cross_entropy(fake_pred, torch.ones(batch_size, 1, device=device, dtype=torch.float32))
        
        # 验证输出
        if torch.isnan(disc_loss):
            raise ValueError("NaN detected in disc_loss")
        
        if torch.isnan(gen_loss):
            raise ValueError("NaN detected in gen_loss")
        
        return disc_loss, gen_loss
        
    except Exception as e:
        raise e


def create_real_embeddings(features, sadj, fadj, device, emb_dim,
                           seed: int | None = None, noise_std: float = 0.005,
                           deterministic: bool = False):
    """
    创建融合基因表达与空间结构信息的真实嵌入，用于对抗训练。

    Args:
        features: 基因表达特征 [n_spots, n_genes]
        sadj: 空间邻接矩阵
        fadj: 特征邻接矩阵（保留参数以保持接口兼容性）
        device: 计算设备
        emb_dim: 目标嵌入维度

    Returns:
        real_emb: 基因+空间融合的真实嵌入 [n_spots, emb_dim]
    """
    # del fadj  # 未使用，仅为兼容旧接口

    with torch.no_grad():
        prev_state = None
        if seed is not None:
            prev_state = torch.random.get_rng_state()
            torch.random.manual_seed(int(seed))

        try:
            features = features.to(device)

            if hasattr(fadj, 'to_dense'):
                fadj_dense = fadj.to_dense().to(device=device, dtype=features.dtype)
            else:
                fadj_dense = fadj.to(device=device, dtype=features.dtype)

            if hasattr(sadj, 'to_dense'):
                sadj_dense_orig = sadj.to_dense().to(device=device, dtype=features.dtype)
            else:
                sadj_dense_orig = sadj.to(device=device, dtype=features.dtype)
            
            sadj_dense = (fadj_dense + sadj_dense_orig) / 2

            n_spots = features.size(0)
            if sadj_dense.size(0) != n_spots or sadj_dense.size(1) != n_spots:
                raise ValueError("Adjacency matrix size mismatch")

            if emb_dim <= 0:
                raise ValueError(f"emb_dim must be positive, got {emb_dim}")

            gene_dim = min(features.size(1), max(1, emb_dim // 2))
            spatial_dim = max(emb_dim - gene_dim, 0)

            if features.size(1) >= gene_dim:
                gene_emb = features[:, :gene_dim].clone()
            else:
                if deterministic and features.size(1) == gene_dim:
                    gene_transform = torch.eye(features.size(1), device=device, dtype=features.dtype)
                else:
                    gene_transform = torch.randn(
                        features.size(1), gene_dim, device=device, dtype=features.dtype
                    ) * 0.1
                gene_emb = torch.mm(features, gene_transform)

            spatial_degrees = torch.sum(sadj_dense, dim=1, keepdim=True)
            spatial_smoothed = torch.mm(sadj_dense, features)
            max_spatial_genes = min(10, spatial_smoothed.size(1))
            spatial_features = torch.cat([spatial_degrees, spatial_smoothed[:, :max_spatial_genes]], dim=1)

            if spatial_dim > 0:
                if spatial_features.size(1) >= spatial_dim:
                    spatial_emb = spatial_features[:, :spatial_dim]
                else:
                    if deterministic and spatial_features.size(1) == spatial_dim:
                        spatial_transform = torch.eye(
                            spatial_features.size(1), device=device, dtype=features.dtype
                        )
                    else:
                        spatial_transform = torch.randn(
                            spatial_features.size(1), spatial_dim, device=device, dtype=features.dtype
                        ) * 0.1
                    spatial_emb = torch.mm(spatial_features, spatial_transform)
            else:
                spatial_emb = torch.zeros(n_spots, 0, device=device, dtype=features.dtype)

            real_emb = torch.cat([gene_emb, spatial_emb], dim=1)

            if real_emb.size(1) < emb_dim:
                padding = torch.zeros(n_spots, emb_dim - real_emb.size(1), device=device, dtype=features.dtype)
                real_emb = torch.cat([real_emb, padding], dim=1)
            elif real_emb.size(1) > emb_dim:
                real_emb = real_emb[:, :emb_dim]

            real_emb = torch.mm(sadj_dense, real_emb)

            if noise_std and noise_std > 0:
                noise = torch.randn_like(real_emb) * float(noise_std)
                real_emb = real_emb + noise

            real_emb = F.normalize(real_emb, p=2, dim=1)

            if torch.isnan(real_emb).any():
                raise ValueError("NaN detected in real embedding")

            if torch.isinf(real_emb).any():
                raise ValueError("Inf detected in real embedding")

            return real_emb
        finally:
            if prev_state is not None:
                torch.random.set_rng_state(prev_state)


def spatial_construct_graph1(adata, radius=150):
    coor = pd.DataFrame(adata.obsm['spatial'])
    coor.index = adata.obs.index
    coor.columns = ['imagerow', 'imagecol']
    adj_array = np.zeros((coor.shape[0], coor.shape[0]))

    nbrs = NearestNeighbors(radius=radius).fit(coor)
    distances, indices = nbrs.radius_neighbors(coor, return_distance=True)

    for it in range(indices.shape[0]):
        adj_array[[it] * indices[it].shape[0], indices[it]] = 1

    edge_count = int(adj_array.sum())
    print(f"The graph contains {edge_count} edges, {adata.n_obs} cells.")
    avg_neighbors = edge_count / adata.n_obs if adata.n_obs else 0
    print(f"{avg_neighbors:.4f} neighbors per cell on average.")

    graph_nei = torch.from_numpy(adj_array)
    graph_neg = torch.ones_like(graph_nei) - graph_nei

    sadj = sp.coo_matrix(adj_array, dtype=np.float32)
    sadj = sadj + sadj.T.multiply(sadj.T > sadj) - sadj.multiply(sadj.T > sadj)
    return sadj, graph_nei, graph_neg


def features_construct_graph(features, k=15):
    print("start features construct graph")
    A = kneighbors_graph(features, k + 1, mode="connectivity", metric="cosine", include_self=True)
    A = A.toarray()
    row, col = np.diag_indices_from(A)
    A[row, col] = 0
    # index = np.argwhere(A > 0)
    # np.savetxt('./result/fadj.csv', index, delimiter=',')
    fadj = sp.coo_matrix(A, dtype=np.float32)
    fadj = fadj + fadj.T.multiply(fadj.T > fadj) - fadj.multiply(fadj.T > fadj)
    return fadj
def _nan2zero(x):
    return torch.where(torch.isnan(x), torch.zeros_like(x), x)


def _nan2inf(x):
    return torch.where(torch.isnan(x), torch.zeros_like(x) + np.inf, x)


def sparse_mx_to_torch_sparse_tensor(sparse_mx):
    """Convert a scipy sparse matrix to a torch sparse tensor."""
    sparse_mx = sparse_mx.tocoo().astype(np.float32)
    indices = torch.from_numpy(np.vstack((sparse_mx.row, sparse_mx.col)).astype(np.int64))
    values = torch.from_numpy(sparse_mx.data)
    shape = torch.Size(sparse_mx.shape)
    return torch.sparse.FloatTensor(indices, values, shape)


def normalize_sparse_matrix(mx):
    """Row-normalize sparse matrix"""
    rowsum = np.array(mx.sum(1))
    r_inv = np.power(rowsum, -1).flatten()
    r_inv[np.isinf(r_inv)] = 0.
    r_mat_inv = sp.diags(r_inv)
    mx = r_mat_inv.dot(mx)
    return mx


class NB(object):
    def __init__(self, theta=None, scale_factor=1.0):
        super(NB, self).__init__()
        self.eps = 1e-10
        self.scale_factor = scale_factor
        self.theta = theta

    def loss(self, y_true, y_pred, mean=True):
        y_pred = y_pred * self.scale_factor
        theta = torch.minimum(self.theta, torch.tensor(1e6))
        t1 = torch.lgamma(theta + self.eps) + torch.lgamma(y_true + 1.0) - torch.lgamma(y_true + theta + self.eps)
        t2 = (theta + y_true) * torch.log(1.0 + (y_pred / (theta + self.eps))) + (
                y_true * (torch.log(theta + self.eps) - torch.log(y_pred + self.eps)))
        final = t1 + t2
        final = _nan2inf(final)
        if mean:
            final = torch.mean(final)
        return final


class ZINB(NB):
    def __init__(self, pi, ridge_lambda=0.0, **kwargs):
        super().__init__(**kwargs)
        self.pi = pi
        self.ridge_lambda = ridge_lambda

    def loss(self, y_true, y_pred, mean=True):
        scale_factor = self.scale_factor
        eps = self.eps
        theta = torch.minimum(self.theta, torch.tensor(1e6))
        nb_case = super().loss(y_true, y_pred, mean=False) - torch.log(1.0 - self.pi + eps)
        y_pred = y_pred * scale_factor
        zero_nb = torch.pow(theta / (theta + y_pred + eps), theta)
        zero_case = -torch.log(self.pi + ((1.0 - self.pi) * zero_nb) + eps)
        result = torch.where(torch.lt(y_true, 1e-8), zero_case, nb_case)
        ridge = self.ridge_lambda * torch.square(self.pi)
        result += ridge
        if mean:
            result = torch.mean(result)
        result = _nan2inf(result)
        return result
