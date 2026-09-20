"""
空间变异基因(SVGs)和高变基因(HVGs)结合的特征选择模块
实现混合特征选择策略以提高细胞类型聚类性能
"""

import numpy as np
import pandas as pd
import scanpy as sc
import warnings

from scipy import stats
from sklearn.neighbors import NearestNeighbors

warnings.filterwarnings("ignore")

try:
    import squidpy as sq
except ImportError:
    sq = None

def identify_svgs_spark_like(adata, n_top_genes=2000, spatial_key='spatial', max_genes=5000):
    """
    使用类似SPARK的方法识别空间变异基因(SVGs)
    基于空间自相关性的统计检验（优化版本）
    
    Args:
        adata: AnnData对象
        n_top_genes: 返回的SVGs数量
        spatial_key: 空间坐标在obsm中的键名
        max_genes: 最大处理基因数（避免计算量过大）
        
    Returns:
        svg_genes: SVGs基因名列表
        svg_scores: 对应的空间变异性分数
    """
    print("Identifying spatially variable genes using optimized SPARK-like method...")
    
    # 获取空间坐标
    if spatial_key not in adata.obsm:
        raise ValueError(f"Spatial coordinates not found in adata.obsm['{spatial_key}']")
    
    coordinates = adata.obsm[spatial_key]
    n_cells = adata.n_obs
    n_genes = adata.n_vars
    
    # 如果基因数量太多，先用简单方法筛选
    if n_genes > max_genes:
        print(f"Too many genes ({n_genes}), pre-filtering to {max_genes} most variable genes...")
        sc.pp.highly_variable_genes(adata, n_top_genes=max_genes, flavor='seurat_v3')
        variable_genes = adata.var['highly_variable']
        adata_subset = adata[:, variable_genes].copy()
        print(f"Pre-filtered to {adata_subset.n_vars} genes")
    else:
        adata_subset = adata.copy()
    
    # 优化的空间权重矩阵构建
    print("Building spatial weight matrix...")
    
    # 使用更高效的k近邻方法
    k_neighbors = min(15, n_cells // 10)  # 自适应选择k
    
    # 构建k近邻图
    nbrs = NearestNeighbors(n_neighbors=k_neighbors+1, algorithm='ball_tree').fit(coordinates)
    distances, indices = nbrs.kneighbors(coordinates)
    
    # 计算带宽（使用k近邻距离的中位数）
    bandwidth = np.median(distances[:, -1])  # 最远邻居的距离
    
    # 构建稀疏的空间权重矩阵（只考虑k近邻）
    spatial_weights = np.zeros((n_cells, n_cells))
    for i in range(n_cells):
        for j in range(1, k_neighbors+1):  # 跳过自己（索引0）
            neighbor_idx = indices[i, j]
            dist = distances[i, j]
            weight = np.exp(-dist**2 / (2 * bandwidth**2))
            spatial_weights[i, neighbor_idx] = weight
            spatial_weights[neighbor_idx, i] = weight  # 对称矩阵
    
    # 批量计算Moran's I（向量化）
    print(f"Computing spatial autocorrelation for {adata_subset.n_vars} genes...")
    spatial_scores, p_values = compute_morans_i_batch(adata_subset, spatial_weights)
    
    # 如果是预筛选的数据，需要映射回原始基因名
    if n_genes > max_genes:
        gene_names = adata_subset.var_names
    else:
        gene_names = adata.var_names
    
    # 创建结果DataFrame
    results_df = pd.DataFrame({
        'gene_name': gene_names,
        'moran_i': spatial_scores,
        'p_value': p_values,
        'adj_p_value': p_values  # 先使用原始p值，避免依赖问题
    })
    
    # 尝试FDR校正
    try:
        from statsmodels.stats.multitest import fdrcorrection
        _, adj_p = fdrcorrection(p_values)
        results_df['adj_p_value'] = adj_p
    except ImportError:
        print("Warning: statsmodels not available, using uncorrected p-values")
        results_df['adj_p_value'] = p_values
    
    # 按空间变异性分数排序并选择top基因
    results_df = results_df.sort_values('moran_i', ascending=False)
    top_svgs = results_df.head(n_top_genes)
    
    print(f"Identified {len(top_svgs)} spatially variable genes")
    print(f"Mean Moran's I: {top_svgs['moran_i'].mean():.4f}")
    print(f"Significant SVGs (FDR < 0.05): {(top_svgs['adj_p_value'] < 0.05).sum()}")

    return top_svgs['gene_name'].tolist(), top_svgs['moran_i'].values


def identify_svgs_squidpy(adata, n_top_genes=2000, spatial_key='spatial'):
    """
    使用Squidpy包识别空间变异基因
    这是一个更成熟和优化的实现
    
    Args:
        adata: AnnData对象
        n_top_genes: 返回的SVGs数量
        spatial_key: 空间坐标在obsm中的键名
        
    Returns:
        svg_genes: SVGs基因名列表
        svg_scores: 对应的空间变异性分数
    """
    print("Identifying spatially variable genes using Squidpy...")
    
    # 检查squidpy是否可用
    if sq is None:
        raise ImportError("Squidpy not available")
    
    try:
        # 使用Squidpy的空间变异基因检测
        sq.gr.spatial_neighbors(adata, spatial_key=spatial_key, coord_type='generic')
        sq.gr.spatial_autocorr(adata, mode='moran')
        
        # 获取Moran's I结果
        moran_results = adata.uns['moranI']
        
        # 按Moran's I分数排序
        moran_results = moran_results.sort_values('I', ascending=False)
        
        # 选择top基因
        top_svgs = moran_results.head(n_top_genes)
        
        print(f"Identified {len(top_svgs)} spatially variable genes using Squidpy")
        print(f"Mean Moran's I: {top_svgs['I'].mean():.4f}")
        
        return top_svgs.index.tolist(), top_svgs['I'].values
        
    except Exception as e:
        print(f"Squidpy method failed: {e}")
        print("Falling back to SPARK-like method...")
        return identify_svgs_spark_like(adata, n_top_genes, spatial_key)


def compute_morans_i_batch(adata, spatial_weights):
    """
    批量计算所有基因的Moran's I统计量（向量化版本）
    
    Args:
        adata: AnnData对象
        spatial_weights: 空间权重矩阵
        
    Returns:
        spatial_scores: 所有基因的Moran's I值
        p_values: 对应的p值
    """
    # 获取表达矩阵
    if hasattr(adata.X, 'toarray'):
        expr_matrix = adata.X.toarray()  # 稀疏矩阵转密集矩阵
    else:
        expr_matrix = adata.X
    
    n_cells, n_genes = expr_matrix.shape
    
    # 中心化表达矩阵
    expr_centered = expr_matrix - np.mean(expr_matrix, axis=0)
    
    # 计算分母（各基因的方差）
    denominators = np.sum(expr_centered**2, axis=0)
    
    # 计算权重总和
    total_weights = np.sum(spatial_weights)
    
    # 向量化计算分子
    # 使用矩阵乘法: W * X * X^T 的对角线之外的元素
    weighted_expr = spatial_weights @ expr_centered  # (n_cells, n_genes)
    numerators = np.sum(expr_centered * weighted_expr, axis=0)  # (n_genes,)
    
    # 计算Moran's I
    spatial_scores = np.zeros(n_genes)
    valid_genes = (denominators > 0) & (total_weights > 0)
    
    spatial_scores[valid_genes] = (n_cells / total_weights) * (numerators[valid_genes] / denominators[valid_genes])
    
    # 简化的p值计算（基于正态近似）
    expected_i = -1 / (n_cells - 1)
    variance_i = 2 / ((n_cells - 1) * (n_cells - 2)) if n_cells > 2 else 1.0
    
    z_scores = (spatial_scores - expected_i) / np.sqrt(variance_i) if variance_i > 0 else np.zeros(n_genes)
    p_values = 2 * (1 - stats.norm.cdf(np.abs(z_scores)))
    
    return spatial_scores, p_values


def identify_hvgs_seurat(adata, n_top_genes=3000, flavor="seurat_v3"):
    """
    使用Seurat方法识别高变基因(HVGs)
    
    Args:
        adata: AnnData对象
        n_top_genes: 返回的HVGs数量
        flavor: HVGs检测方法
        
    Returns:
        hvg_genes: HVGs基因名列表
        hvg_scores: 对应的变异性分数
    """
    print(f"Identifying highly variable genes using {flavor} method...")
    
    # 过滤低表达基因
    sc.pp.filter_genes(adata, min_cells=100)
    
    # 识别高变基因
    sc.pp.highly_variable_genes(adata, flavor=flavor, n_top_genes=n_top_genes)
    
    # 获取高变基因信息
    hvg_info = adata.var[adata.var['highly_variable']]
    
    if flavor == "seurat_v3":
        score_col = 'highly_variable_rank'
        hvg_scores = -hvg_info[score_col].values  # 负号因为rank越小越好
    else:
        score_col = 'dispersions_norm'
        hvg_scores = hvg_info[score_col].values
    
    hvg_genes = hvg_info.index.tolist()
    
    print(f"Identified {len(hvg_genes)} highly variable genes")
    
    return hvg_genes, hvg_scores


def combine_hvgs_svgs(adata, hvg_genes, svg_genes,
                     hvg_scores=None, svg_scores=None,
                     method='union', hvg_weight=0.5, svg_weight=0.5,
                     target_genes: int | None = None):
    """
    结合HVGs和SVGs生成最终的特征基因集
    
    Args:
        adata: AnnData对象
        hvg_genes: HVGs基因列表
        svg_genes: SVGs基因列表
        hvg_scores: HVGs得分（可选）
        svg_scores: SVGs得分（可选）
        method: 结合方法 ('union', 'intersection', 'weighted_union')
        hvg_weight: HVGs权重（用于weighted方法）
        svg_weight: SVGs权重（用于weighted方法）
            target_genes: 若提供，则限制最终基因数量不超过此值
        
    Returns:
        final_genes: 最终选择的基因列表
        gene_info: 包含基因信息的DataFrame
    """
    print(f"Combining HVGs and SVGs using {method} method...")
    
    hvg_set = set(hvg_genes)
    svg_set = set(svg_genes)

    if method == 'union':
        ordered_union = list(dict.fromkeys(list(hvg_genes) + list(svg_genes)))
        final_genes = ordered_union
        print(f"Union method: {len(hvg_set)} HVGs + {len(svg_set)} SVGs = {len(final_genes)} ordered unique genes")

    elif method == 'intersection':
        final_genes = [gene for gene in hvg_genes if gene in svg_set]
        print(f"Intersection method: {len(final_genes)} genes found in both HVGs and SVGs")

    elif method == 'hvg':
        final_genes = list(hvg_genes)
        print(f"HVG-only method: {len(final_genes)} HVGs selected")

    elif method == 'svg':
        final_genes = list(svg_genes)
        print(f"SVG-only method: {len(final_genes)} SVGs selected")

    elif method == 'weighted_union':
        gene_scores = {}

        # 归一化函数
        def normalize_scores(scores):
            if scores is None or len(scores) == 0:
                return None
            s_min, s_max = np.min(scores), np.max(scores)
            if s_max > s_min:
                return (scores - s_min) / (s_max - s_min)
            return np.ones_like(scores)

        if hvg_scores is not None:
            norm_hvg_scores = normalize_scores(hvg_scores)
            hvg_score_dict = dict(zip(hvg_genes, norm_hvg_scores))
        else:
            # 如果没有分数，使用排名归一化 (1.0 为最高排名)
            max_rank = len(hvg_genes)
            hvg_score_dict = {gene: (max_rank - idx) / max_rank for idx, gene in enumerate(hvg_genes)}

        if svg_scores is not None:
            norm_svg_scores = normalize_scores(svg_scores)
            svg_score_dict = dict(zip(svg_genes, norm_svg_scores))
        else:
            # 如果没有分数，使用排名归一化 (1.0 为最高排名)
            max_rank = len(svg_genes)
            svg_score_dict = {gene: (max_rank - idx) / max_rank for idx, gene in enumerate(svg_genes)}

        all_genes = set(adata.var_names)
        for gene in all_genes:
            score = 0.0
            if gene in hvg_score_dict:
                score += float(hvg_weight) * hvg_score_dict[gene]
            if gene in svg_score_dict:
                score += float(svg_weight) * svg_score_dict[gene]
            if score > 0:
                gene_scores[gene] = score

        sorted_genes = sorted(gene_scores.items(), key=lambda item: (-item[1], item[0]))
        if target_genes is not None:
            target_n_genes = min(target_genes, len(sorted_genes))
        else:
            target_n_genes = min(len(hvg_genes) + len(svg_genes), len(sorted_genes))
        final_genes = [gene for gene, _ in sorted_genes[:target_n_genes]]

        print(f"Weighted union method: Selected {len(final_genes)} genes based on combined scores")

    else:
        raise ValueError(f"Unknown method: {method}")

    if target_genes is not None and len(final_genes) > target_genes:
        print(f"Trimming gene list from {len(final_genes)} to {target_genes} to satisfy target size")
        final_genes = final_genes[:target_genes]

    if target_genes is not None and len(final_genes) < target_genes:
        print(f"Warning: Only {len(final_genes)} genes selected (target {target_genes})")

    final_genes_set = set(final_genes)

    gene_info = pd.DataFrame({
        'gene_name': final_genes,
        'is_hvg': [gene in hvg_set for gene in final_genes],
        'is_svg': [gene in svg_set for gene in final_genes],
        'selection_type': ['both' if (gene in hvg_set and gene in svg_set)
                          else 'hvg_only' if gene in hvg_set
                          else 'svg_only' for gene in final_genes]
    })
    
    # 统计信息
    both_count = (gene_info['selection_type'] == 'both').sum()
    hvg_only_count = (gene_info['selection_type'] == 'hvg_only').sum()
    svg_only_count = (gene_info['selection_type'] == 'svg_only').sum()
    
    print(f"Final gene set composition:")
    print(f"  - Both HVG and SVG: {both_count}")
    print(f"  - HVG only: {hvg_only_count}")
    print(f"  - SVG only: {svg_only_count}")
    print(f"  - Total: {len(final_genes)}")
    
    return final_genes, gene_info


def hybrid_feature_selection(adata, n_hvgs=2000, n_svgs=2000,
                           combine_method='union',
                           hvg_method='seurat_v3', svg_method='auto',
                           spatial_key='spatial',
                           hvg_weight=0.5, svg_weight=0.5,
                           target_genes: int | None = None):
    """
    混合特征选择：结合HVGs和SVGs的主函数
    
    Args:
        adata: AnnData对象
        n_hvgs: HVGs数量
        n_svgs: SVGs数量
    combine_method: 结合方法 ('union', 'intersection', 'weighted_union', 'hvg', 'svg')
        hvg_method: HVGs检测方法
        svg_method: SVGs检测方法 ('auto', 'squidpy', 'spark_like')
        spatial_key: 空间坐标键名
        hvg_weight: HVGs权重
        svg_weight: SVGs权重
        target_genes: 期望的最终基因数量（若为None则不强制限制）
        
    Returns:
        adata_subset: 包含选择基因的AnnData对象
        selection_info: 选择信息字典
    """
    print("=== Hybrid Feature Selection: HVGs + SVGs ===")
    print(f"Input data: {adata.n_obs} cells × {adata.n_vars} genes")
    
    # 备份原始数据
    adata_copy = adata.copy()
    
    # 1. 识别HVGs
    print("\n1. Identifying Highly Variable Genes (HVGs)...")
    hvg_genes, hvg_scores = identify_hvgs_seurat(adata_copy, n_hvgs, hvg_method)
    
    # 2. 识别SVGs
    print("\n2. Identifying Spatially Variable Genes (SVGs)...")
    if svg_method == 'auto':
        # 尝试使用squidpy，如果失败则使用spark_like
        try:
            svg_genes, svg_scores = identify_svgs_squidpy(adata_copy, n_svgs, spatial_key)
        except:
            svg_genes, svg_scores = identify_svgs_spark_like(adata_copy, n_svgs, spatial_key)
    elif svg_method == 'squidpy':
        svg_genes, svg_scores = identify_svgs_squidpy(adata_copy, n_svgs, spatial_key)
    elif svg_method == 'spark_like':
        svg_genes, svg_scores = identify_svgs_spark_like(adata_copy, n_svgs, spatial_key)
    else:
        raise ValueError(f"Unknown SVG method: {svg_method}")
    
    # 3. 结合HVGs和SVGs
    print("\n3. Combining HVGs and SVGs...")
    final_genes, gene_info = combine_hvgs_svgs(
        adata_copy, hvg_genes, svg_genes,
        hvg_scores, svg_scores,
        combine_method, hvg_weight, svg_weight,
        target_genes=target_genes
    )
    
    # 4. 创建子集数据
    adata_subset = adata[:, final_genes].copy()
    
    # 5. 保存选择信息
    selection_info = {
        'n_hvgs': len(hvg_genes),
        'n_svgs': len(svg_genes),
        'n_final': len(final_genes),
        'hvg_genes': hvg_genes,
        'svg_genes': svg_genes,
        'final_genes': final_genes,
        'gene_info': gene_info,
        'method': combine_method,
        'hvg_weight': hvg_weight,
        'svg_weight': svg_weight
    }
    
    # 在AnnData对象中添加标记
    adata_subset.var['is_hvg'] = gene_info.set_index('gene_name')['is_hvg']
    adata_subset.var['is_svg'] = gene_info.set_index('gene_name')['is_svg']
    adata_subset.var['selection_type'] = gene_info.set_index('gene_name')['selection_type']
    
    print(f"\n=== Selection Summary ===")
    print(f"Original genes: {adata.n_vars}")
    print(f"Selected genes: {len(final_genes)} ({len(final_genes)/adata.n_vars*100:.1f}%)")
    print(f"HVGs identified: {len(hvg_genes)}")
    print(f"SVGs identified: {len(svg_genes)}")
    print(f"Overlap: {len(set(hvg_genes) & set(svg_genes))}")
    
    return adata_subset, selection_info


def normalize_with_hybrid_selection(
    adata,
    n_hvgs=2000,
    n_svgs=1000,
    combine_method='union',
    spatial_key='spatial',
    hvg_method='seurat_v3',
    svg_method='auto',
    hvg_weight=0.5,
    svg_weight=0.5,
        target_genes: int | None = None,
):
    """
    带有混合特征选择的数据标准化函数
    替代原来的normalize函数
    
    Args:
        adata: AnnData对象
        n_hvgs: HVGs数量
        n_svgs: SVGs数量
        combine_method: 结合方法
        spatial_key: 空间坐标键名
        hvg_method: HVGs检测方法
        svg_method: SVGs检测方法
        hvg_weight: HVG得分权重（用于加权融合）
        svg_weight: SVG得分权重（用于加权融合）
            target_genes: 若提供，则限制最终基因数量不超过此值
        
    Returns:
        标准化后的AnnData对象
    """
    print("Starting normalization with hybrid feature selection...")
    
    # 基础预处理
    sc.pp.filter_genes(adata, min_cells=100)
    
    # 混合特征选择
    adata_selected, selection_info = hybrid_feature_selection(
        adata,
        n_hvgs=n_hvgs,
        n_svgs=n_svgs,
        combine_method=combine_method,
        hvg_method=hvg_method,
        svg_method=svg_method,
        spatial_key=spatial_key,
        hvg_weight=hvg_weight,
        svg_weight=svg_weight,
            target_genes=target_genes,
    )
    
    # 标准化
    print("Normalizing expression data...")
    adata_selected.X = adata_selected.X / np.sum(adata_selected.X, axis=1).reshape(-1, 1) * 10000
    sc.pp.scale(adata_selected, zero_center=False, max_value=10)
    
    # 保存选择信息到uns
    adata_selected.uns['feature_selection'] = selection_info
    
    print(f"Normalization completed. Final data shape: {adata_selected.shape}")
    
    return adata_selected
