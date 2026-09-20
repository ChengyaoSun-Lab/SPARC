"""
SPARC DLPFC 数据生成脚本
用于处理Visium空间转录组数据并构建图结构（无图像特征）。
"""
from __future__ import division
from __future__ import print_function

import json
import os
import argparse
import random
import sys
from datetime import datetime
from pathlib import Path
from typing import Dict, Any

import numpy as np
import pandas as pd
import torch
import anndata as ad
import scanpy as sc
import scipy.sparse as sp

from config import Config
from utils import features_construct_graph, spatial_construct_graph1
from spatial_feature_selection import normalize_with_hybrid_selection


DATASETS = (
    "151507", "151508", "151509", "151510", "151669", "151670",
    "151671", "151672", "151673", "151674", "151675", "151676",
)


def set_global_seed(seed: int | None) -> None:
    """Set seeds for reproducible preprocessing."""
    if seed is None:
        return
    seed = int(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _build_preprocess_spec(dataset: str, config: Config, k: int, radius: int, dataset_seed: int | None = None) -> Dict[str, Any]:
    """Construct a stable, path-independent preprocessing contract."""
    return {
        "dataset": dataset,
        "fdim": int(config.fdim),
        "k": int(k),
        "radius": int(radius),
        "hvg_ratio": float(getattr(config, "hvg_ratio", 0.7)),
        "svg_ratio": float(getattr(config, "svg_ratio", 0.5)),
        "combine_method": getattr(config, "combine_method", "union"),
        "svg_method": getattr(config, "svg_method", "auto"),
        "hvg_weight": float(getattr(config, "hvg_weight", 0.5)),
        "svg_weight": float(getattr(config, "svg_weight", 0.5)),
        "seed": int(getattr(config, "seed", 0)),
        "dataset_seed": int(dataset_seed) if dataset_seed is not None else None,
    }


def _json_default(obj):
    if isinstance(obj, (np.integer, np.int64)):
        return int(obj)
    if isinstance(obj, (np.floating, np.float32, np.float64)):
        return float(obj)
    if isinstance(obj, (np.ndarray, list, tuple)):
        return [ _json_default(v) for v in obj ] if isinstance(obj, np.ndarray) else list(obj)
    if isinstance(obj, pd.DataFrame):
        return obj.to_dict(orient='records')
    if isinstance(obj, pd.Series):
        return obj.to_list()
    if isinstance(obj, datetime):
        return obj.isoformat() + "Z"
    return str(obj)

def load_ST_file(
    dataset,
    highly_genes,
    k,
    radius,
    config,
    dataset_seed: int | None = None,
    data_root: str | Path = "data",
):
    """
    加载空间转录组数据文件并进行预处理
    
    Args:
        dataset: 数据集名称
        highly_genes: 高变基因数量（或用于HVGs的数量）
        k: 特征图k近邻参数
        radius: 空间图半径参数
        config: 配置对象
        
    Returns:
        预处理后的AnnData对象
    """
    path = Path(data_root) / "DLPFC" / dataset
    labels_path = os.path.join(path, "metadata.tsv")

    # 加载Visium数据
    adata1 = sc.read_visium(str(path), count_file='filtered_feature_bc_matrix.h5', load_images=True)
    adata1.var_names_make_unique()

    # Align annotations explicitly by barcode. Positional alignment silently
    # corrupts labels when metadata rows are reordered.
    annotation = pd.read_table(labels_path, sep='\t', index_col=0)
    if not annotation.index.is_unique:
        raise ValueError(f"{labels_path} contains duplicate barcodes")
    label_column = "layer_guess_reordered"
    if label_column not in annotation.columns:
        raise KeyError(f"{labels_path} has no {label_column!r} column")
    missing_barcodes = adata1.obs_names.difference(annotation.index)
    unknown_barcodes = annotation.index.difference(adata1.obs_names)
    if not missing_barcodes.empty or not unknown_barcodes.empty:
        preview = ", ".join(map(str, missing_barcodes[:5]))
        raise ValueError(
            f"{labels_path} lacks {len(missing_barcodes)} Visium barcode(s)"
            f"{f', e.g. {preview}' if preview else ''} and contains "
            f"{len(unknown_barcodes)} barcode(s) absent from the count matrix"
        )
    aligned_labels = annotation.reindex(adata1.obs_names)[label_column]
    keep = aligned_labels.notna().to_numpy()
    labels = aligned_labels.iloc[np.flatnonzero(keep)].astype(str)
    obs_names = adata1.obs_names[keep]
    positions = np.asarray(adata1.obsm['spatial'])[keep]
    data = adata1.X[keep].toarray()

    label_mapping = {
        'WM': '0', 'Layer1': '1', 'Layer2': '2', 'Layer3': '3',
        'Layer4': '4', 'Layer5': '5', 'Layer6': '6'
    }
    unknown_labels = sorted(set(labels) - set(label_mapping))
    if unknown_labels:
        raise ValueError(f"Unexpected DLPFC label(s): {unknown_labels}")
    ground = labels.map(label_mapping)

    # 创建新的AnnData对象
    adata = ad.AnnData(
        pd.DataFrame(
            data, 
            index=obs_names, 
            columns=np.array(adata1.var.index), 
            dtype=np.float32
        )
    )
    
    # 设置观测和变量信息
    adata.var_names_make_unique()
    adata.obs['ground_truth'] = labels.to_numpy()
    adata.obs['ground'] = ground.to_numpy()
    adata.obsm['spatial'] = positions
    adata.obs['array_row'] = adata1.obs.loc[obs_names, 'array_row'].to_numpy()
    adata.obs['array_col'] = adata1.obs.loc[obs_names, 'array_col'].to_numpy()
    adata.uns['spatial'] = adata1.uns['spatial']
    adata.var['gene_ids'] = adata1.var['gene_ids']
    adata.var['feature_types'] = adata1.var['feature_types']
    adata.var['genome'] = adata1.var['genome']
    
    # 数据标准化和特征选择 - 使用混合特征选择
    print("Using hybrid feature selection (HVGs + SVGs)...")
    
    # 保存原始数据副本，用于后续补充基因
    adata_copy = adata.copy()
    
    # 从配置获取参数，确保最终基因数量匹配fdim
    n_hvgs = int(highly_genes * getattr(config, 'hvg_ratio', 0.7))
    n_svgs = int(highly_genes * getattr(config, 'svg_ratio', 0.5))
    combine_method = getattr(config, 'combine_method', 'union')
    svg_method = getattr(config, 'svg_method', 'auto')
    hvg_weight = float(getattr(config, 'hvg_weight', 0.5))
    svg_weight = float(getattr(config, 'svg_weight', 0.5))
    
    print(f"Feature selection parameters:")
    print(f"  - Target HVGs: {n_hvgs}")
    print(f"  - Target SVGs: {n_svgs}")
    print(f"  - Combine method: {combine_method}")
    print(f"  - SVG method: {svg_method}")
    print(f"  - HVG weight: {hvg_weight:.3f}  SVG weight: {svg_weight:.3f}")
    print(f"  - Target final genes (fdim): {highly_genes}")
    
    # 使用混合特征选择
    adata = normalize_with_hybrid_selection(
        adata,
        n_hvgs=n_hvgs,
        n_svgs=n_svgs,
        combine_method=combine_method,
        svg_method=svg_method,
        hvg_weight=hvg_weight,
        svg_weight=svg_weight,
        target_genes=highly_genes,
    )
    
    # 确保最终基因数量匹配fdim
    current_genes = adata.n_vars
    if current_genes != highly_genes:
        print(f"Adjusting gene count from {current_genes} to {highly_genes} to match fdim...")
        if current_genes > highly_genes:
            trimmed_genes = list(adata.var_names)[:highly_genes]
            adata = adata[:, trimmed_genes].copy()
        else:
            remaining_genes = highly_genes - current_genes
            print(f"Need {remaining_genes} more genes, selecting additional HVGs...")
            existing = set(adata.var_names)
            available_genes = [g for g in adata_copy.var_names if g not in existing]
            if available_genes:
                additional_genes = available_genes[:remaining_genes]
                final_genes = list(adata.var_names) + additional_genes
                adata_extended = adata_copy[:, final_genes].copy()
                adata_extended.X = adata_extended.X / np.sum(adata_extended.X, axis=1).reshape(-1, 1) * 10000
                sc.pp.scale(adata_extended, zero_center=False, max_value=10)
                adata = adata_extended
            else:
                print("Warning: No additional genes available to reach target fdim")

        print(f"Hybrid selection result: {adata.n_vars} genes selected (target: {highly_genes})")

    if 'feature_selection' in adata.uns:
        selection_info = adata.uns['feature_selection']
        selection_info['final_genes'] = list(adata.var_names)
        selection_info['n_final'] = len(selection_info['final_genes'])
        gene_info = selection_info.get('gene_info')
        if isinstance(gene_info, pd.DataFrame):
            gene_info = gene_info[gene_info['gene_name'].isin(adata.var_names)].copy()
            missing_genes = [g for g in adata.var_names if g not in set(gene_info['gene_name'])]
            if missing_genes:
                supplemental = pd.DataFrame({
                    'gene_name': missing_genes,
                    'is_hvg': [False] * len(missing_genes),
                    'is_svg': [False] * len(missing_genes),
                    'selection_type': ['supplemental'] * len(missing_genes),
                })
                gene_info = pd.concat([gene_info, supplemental], ignore_index=True)
            selection_info['gene_info'] = gene_info.reset_index(drop=True)

    adata.uns['preprocess_spec'] = _build_preprocess_spec(dataset, config, k, radius, dataset_seed)
    
    # 构建图结构
    fadj = features_construct_graph(adata.X, k=k)
    sadj, _, _ = spatial_construct_graph1(adata, radius=radius)

    adata.obsm["fadj"] = fadj
    adata.obsm["sadj"] = sadj
    
    print("Skipping image feature extraction (image modality removed).")
    
    adata.var_names_make_unique()
    return adata


def validate_preprocessed_cache(
    path: str | Path,
    *,
    dataset: str,
    config: Config,
    dataset_seed: int,
) -> Path:
    """Validate that a DLPFC cache matches the requested preprocessing contract."""
    cache_path = Path(path)
    if not cache_path.is_file():
        raise FileNotFoundError(f"Missing DLPFC cache: {cache_path}")
    adata = sc.read_h5ad(cache_path, backed="r")
    try:
        missing = {"ground", "ground_truth"} - set(adata.obs.columns)
        missing |= {"fadj", "sadj"} - set(adata.obsm.keys())
        if missing:
            raise ValueError(f"{cache_path} is missing required fields: {sorted(missing)}")
        dense_graphs = [
            name for name in ("fadj", "sadj")
            if not sp.issparse(adata.obsm[name])
        ]
        if dense_graphs:
            raise TypeError(
                f"{cache_path} graph(s) must be scipy sparse matrices: {dense_graphs}"
            )
        if sp.issparse(adata.X):
            raise TypeError(
                f"{cache_path} expression matrix must be dense for DLPFC training"
            )
        if adata.n_obs < 1 or adata.n_vars != int(config.fdim):
            raise ValueError(
                f"{cache_path} has shape {adata.shape}; expected a non-empty cache "
                f"with {config.fdim} features"
            )
        if not adata.obs_names.is_unique or not adata.var_names.is_unique:
            raise ValueError(f"{cache_path} has duplicate spot or gene identifiers")
        if adata.obs["ground"].isna().any() or adata.obs["ground_truth"].isna().any():
            raise ValueError(f"{cache_path} contains missing manual labels")
        expected_shape = (adata.n_obs, adata.n_obs)
        wrong_shapes = {
            name: tuple(adata.obsm[name].shape)
            for name in ("fadj", "sadj")
            if tuple(adata.obsm[name].shape) != expected_shape
        }
        if wrong_shapes:
            raise ValueError(
                f"{cache_path} has graph shapes {wrong_shapes}; expected {expected_shape}"
            )
        matrices = {"X": np.asarray(adata.X)}
        matrices.update({name: adata.obsm[name].data for name in ("fadj", "sadj")})
        non_finite = [
            name for name, values in matrices.items()
            if not np.isfinite(values).all()
        ]
        if non_finite:
            raise ValueError(
                f"{cache_path} contains non-finite values in: {non_finite}"
            )
        actual_spec = adata.uns.get("preprocess_spec")
        if not isinstance(actual_spec, dict):
            raise ValueError(f"{cache_path} has no valid preprocess_spec")
        expected_spec = _build_preprocess_spec(
            dataset, config, config.k, config.radius, dataset_seed
        )
        mismatches = {
            key: {"expected": expected, "actual": actual_spec.get(key)}
            for key, expected in expected_spec.items()
            if key not in actual_spec or actual_spec[key] != expected
        }
        if mismatches:
            raise ValueError(
                f"{cache_path} was built with incompatible preprocessing settings: "
                f"{mismatches}"
            )
    finally:
        adata.file.close()
    return cache_path


def process_datasets(
    datasets,
    config_file,
    *,
    data_root: str | Path = "data",
    output_root: str | Path = "generate_data/DLPFC",
    validate_only: bool = False,
):
    """
    批量处理数据集
    
    Args:
        datasets: 数据集列表
        config_file: 配置文件路径
        run_path: 本次运行的根目录，用于隔离文件
    """
    # 确保输出目录存在
    output_dir = Path(output_root)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    config = Config(config_file)

    base_seed = getattr(config, 'seed', None)
    set_global_seed(base_seed)

    outputs: Dict[str, str] = {}

    for dataset in datasets:
        print(f"Processing dataset: {dataset}")
        sys.stdout.flush()
        
        savepath = output_dir / dataset
        savepath.mkdir(parents=True, exist_ok=True)

        try:
            if base_seed is not None:
                dataset_seed = int(base_seed) + DATASETS.index(dataset)
                set_global_seed(dataset_seed)
            else:
                raise ValueError("DLPFC preprocessing requires a configured seed")
            output_file = savepath / 'SPARC.h5ad'
            if validate_only:
                validate_preprocessed_cache(
                    output_file,
                    dataset=dataset,
                    config=config,
                    dataset_seed=dataset_seed,
                )
                outputs[dataset] = str(output_file)
                print(f"Dataset {dataset} cache validated successfully")
                continue
            adata = load_ST_file(
                dataset,
                config.fdim,
                config.k,
                config.radius,
                config,
                dataset_seed=dataset_seed,
                data_root=data_root,
            )
            print("Saving data...")
            temporary_output = output_file.with_name(
                f".{output_file.stem}.{os.getpid()}.tmp.h5ad"
            )
            try:
                adata.write(temporary_output)
                validate_preprocessed_cache(
                    temporary_output,
                    dataset=dataset,
                    config=config,
                    dataset_seed=dataset_seed,
                )
                temporary_output.replace(output_file)
            finally:
                if temporary_output.exists():
                    temporary_output.unlink()
            metadata_file = savepath / 'SPARC_metadata.json'
            metadata: Dict[str, Any] = {
                "dataset": dataset,
                "generated_at": datetime.utcnow().isoformat() + "Z",
                "config_file": getattr(config, 'config_file', None),
                "preprocess_spec": adata.uns.get('preprocess_spec'),
                "feature_selection": adata.uns.get('feature_selection'),
                "seed": dataset_seed,
            }
            cfg_path = metadata.get("config_file")
            if cfg_path and os.path.isfile(cfg_path):
                with open(cfg_path, 'r', encoding='utf-8') as cf:
                    metadata["config_snapshot"] = cf.read()
            if metadata["feature_selection"] and isinstance(metadata["feature_selection"], dict):
                fs = metadata["feature_selection"]
                if isinstance(fs.get('gene_info'), pd.DataFrame):
                    fs['gene_info'] = fs['gene_info'].to_dict(orient='records')
            with open(metadata_file, 'w', encoding='utf-8') as mf:
                json.dump(metadata, mf, indent=2, ensure_ascii=False, default=_json_default)
            print(f"Dataset {dataset} processed successfully")
            sys.stdout.flush()
            outputs[dataset] = str(output_file)
        except Exception as e:
            print(f"Error processing dataset {dataset}: {e}")
            import traceback
            traceback.print_exc()
            sys.stdout.flush()
            continue

    missing = sorted(set(datasets) - set(outputs))
    if missing:
        raise RuntimeError(
            "DLPFC preprocessing failed for: " + ", ".join(missing)
        )

    return outputs


def main():
    """主函数"""
    # 只在直接运行脚本时设置GPU，避免覆盖从父进程传来的GPU设置
    if "CUDA_VISIBLE_DEVICES" not in os.environ:
        try:
            default_cfg = Config('./config/DLPFC.ini')
            os.environ["CUDA_VISIBLE_DEVICES"] = str(getattr(default_cfg, 'gpu_id', 0))
        except Exception:
            os.environ["CUDA_VISIBLE_DEVICES"] = "0"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=str, default='./config/DLPFC.ini',
                       help='配置文件路径')
    parser.add_argument(
        '--data-root', default='data',
        help='Root directory containing DLPFC/<slice> raw Visium inputs.',
    )
    parser.add_argument(
        '--output-root', default='generate_data/DLPFC',
        help='Destination root for per-slice SPARC.h5ad caches.',
    )
    parser.add_argument(
        '--datasets', default=','.join(DATASETS),
        help='Comma-separated DLPFC slice IDs (default: all 12 paper slices).',
    )
    parser.add_argument(
        '--validate-only', action='store_true',
        help='Validate existing caches against the config without preprocessing raw data.',
    )
    args = parser.parse_args()
    datasets = [item.strip() for item in args.datasets.split(',') if item.strip()]
    if len(datasets) != len(set(datasets)):
        parser.error('duplicate DLPFC slices are not allowed')
    unknown = sorted(set(datasets) - set(DATASETS))
    if unknown:
        parser.error('unknown DLPFC slice(s): ' + ', '.join(unknown))
    if not datasets:
        parser.error('at least one DLPFC slice is required')

    process_datasets(
        datasets,
        args.config,
        data_root=args.data_root,
        output_root=args.output_root,
        validate_only=args.validate_only,
    )


if __name__ == "__main__":
    main()
