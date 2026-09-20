"""Independent SPARC MBA preprocessing; reads only this dataset's INI and raw files."""
from __future__ import annotations
import argparse
import json
import os
from pathlib import Path
import numpy as np
import pandas as pd
from config import Config

dataset = "Mouse_Brain_Sagittal_Anterior_Section"
DISPLAY_NAME = "MBA"
DEFAULT_CONFIG = "config/Mouse_Brain_Sagittal_Anterior_Section.ini"
DEFAULT_OUTPUT = "generate_data/Mouse_Brain_Sagittal_Anterior_Section/SPARC.h5ad"
FEATURE_FIELDS = ("hvg_ratio", "svg_ratio", "combine_method", "svg_method", "hvg_weight", "svg_weight")


def get_feature_selection(config):
    return {key: getattr(config, key) for key in FEATURE_FIELDS}


def preprocess_spec(config, *, seed):
    return {"dataset": dataset, "fdim": config.fdim, "k": config.k,
            "radius": config.radius, "seed": seed, **get_feature_selection(config)}


def _raw_visium_paths(data_root):
    source = Path(data_root) / dataset
    count_file = "Mouse_Brain_Sagittal_Anterior_Section_filtered_feature_bc_matrix.h5"
    metadata = source / "metadata.tsv"
    missing = [p for p in (source / count_file, metadata) if not p.is_file()]
    if missing:
        raise FileNotFoundError(f"Missing {DISPLAY_NAME} raw inputs: {missing}")
    return source, metadata, count_file


def validate_preprocessed(path: Path, *, config: Config, seed: int | None = None) -> None:
    """Fail early when a cache cannot supply the exact graph-training inputs."""
    import scanpy as sc
    import scipy.sparse as sp

    if not path.is_file():
        raise FileNotFoundError(f"Missing preprocessed {dataset} data: {path}")
    adata = sc.read_h5ad(path, backed="r")
    try:
        missing = {"ground"} - set(adata.obs.columns)
        missing |= {"fadj", "sadj"} - set(adata.obsm.keys())
        if missing:
            raise ValueError(f"{path} is missing required fields: {sorted(missing)}")
        dense_graphs = [
            name for name in ("fadj", "sadj")
            if not sp.issparse(adata.obsm[name])
        ]
        if dense_graphs:
            raise TypeError(
                f"{path} graph(s) must be scipy sparse matrices: {dense_graphs}"
            )
        if adata.n_obs < 1:
            raise ValueError(f"{path} contains no spots")
        if not adata.obs_names.is_unique or not adata.var_names.is_unique:
            raise ValueError(f"{path} has duplicate spot or gene identifiers")
        if adata.obs["ground"].isna().any():
            raise ValueError(f"{path} contains missing ground-truth labels")
        expected_fdim = int(vars(config)["fdim"])
        if adata.n_vars != expected_fdim:
            raise ValueError(
                f"{path} has {adata.n_vars} features; expected {expected_fdim} for {dataset}"
            )
        expected_shape = (adata.n_obs, adata.n_obs)
        wrong_shapes = {
            name: tuple(adata.obsm[name].shape)
            for name in ("fadj", "sadj")
            if tuple(adata.obsm[name].shape) != expected_shape
        }
        if wrong_shapes:
            raise ValueError(
                f"{path} has graph shapes {wrong_shapes}; expected {expected_shape}"
            )
        expression = adata.X.to_memory() if hasattr(adata.X, "to_memory") else adata.X
        expression_values = expression.data if sp.issparse(expression) else np.asarray(expression)
        matrices = {"X": expression_values}
        matrices.update({name: adata.obsm[name].data for name in ("fadj", "sadj")})
        non_finite = [
            name for name, values in matrices.items()
            if not np.isfinite(values).all()
        ]
        if non_finite:
            raise ValueError(f"{path} contains non-finite values in: {non_finite}")
        if seed is not None:
            actual_spec = adata.uns.get("preprocess_spec")
            if not isinstance(actual_spec, dict):
                raise ValueError(f"{path} has no valid preprocess_spec")
            expected_spec = preprocess_spec(config, seed=seed)
            mismatches = {
                key: {"expected": expected, "actual": actual_spec.get(key)}
                for key, expected in expected_spec.items()
                if key not in actual_spec or actual_spec[key] != expected
            }
            if mismatches:
                raise ValueError(
                    f"{path} was built with incompatible preprocessing settings: {mismatches}"
                )
    finally:
        adata.file.close()


def _prepare_visium_cache(
    destination: Path,
    *,
    config: Config,
    data_root: Path,
    seed: int,
) -> None:
    """Build one publication cache while retaining the historical preprocessing math."""
    if destination.exists():
        validate_preprocessed(destination, config=config, seed=seed)
        return

    source, metadata_path, count_file = _raw_visium_paths(data_root)

    import random
    import scipy.sparse as sp
    import scanpy as sc
    import torch

    from spatial_feature_selection import normalize_with_hybrid_selection
    from utils import features_construct_graph, spatial_construct_graph1

    params = vars(config)
    feature_selection = get_feature_selection(config)
    # Match the historical generators before feature selection. Some SVG/HVG
    # implementations can delegate to randomized helpers.
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    display_name = DISPLAY_NAME
    print(f"Preparing {display_name} cache at {destination}", flush=True)
    adata = sc.read_visium(source, count_file=count_file, load_images=True)
    adata.var_names_make_unique()
    labels = pd.read_table(metadata_path, sep="\t", index_col=0)
    if not labels.index.is_unique:
        raise ValueError(f"{metadata_path} contains duplicate spot identifiers")
    if "ground_truth" not in labels.columns:
        raise KeyError(f"{metadata_path} has no ground_truth column")
    missing_annotations = adata.obs_names.difference(labels.index)
    unknown_annotations = labels.index.difference(adata.obs_names)
    if not missing_annotations.empty or not unknown_annotations.empty:
        raise ValueError(
            f"{display_name} count/annotation barcode mismatch: "
            f"{len(missing_annotations)} count barcode(s) lack annotations and "
            f"{len(unknown_annotations)} annotation barcode(s) lack counts"
        )
    # Preserve the count-matrix order regardless of metadata row order.
    labels = labels.reindex(adata.obs_names)
    if labels["ground_truth"].isna().any():
        raise ValueError(f"{metadata_path} contains missing ground_truth labels")
    adata.obs["ground_truth"] = labels["ground_truth"].astype(str).to_numpy()
    adata.obs["ground"] = adata.obs["ground_truth"]
    if sp.issparse(adata.X):
        adata.X = adata.X.toarray()
    raw_adata = adata.copy()

    fdim = int(params["fdim"])
    selected = normalize_with_hybrid_selection(
        adata,
        n_hvgs=int(fdim * float(feature_selection["hvg_ratio"])),
        n_svgs=int(fdim * float(feature_selection["svg_ratio"])),
        combine_method=str(feature_selection["combine_method"]),
        svg_method=str(feature_selection["svg_method"]),
        hvg_weight=float(feature_selection["hvg_weight"]),
        svg_weight=float(feature_selection["svg_weight"]),
        target_genes=fdim,
    )
    if selected.n_vars > fdim:
        selected = selected[:, list(selected.var_names)[:fdim]].copy()
    elif selected.n_vars < fdim:
        existing = set(selected.var_names)
        extra = [gene for gene in raw_adata.var_names if gene not in existing][:fdim - selected.n_vars]
        if len(extra) != fdim - selected.n_vars:
            raise ValueError(
                f"{display_name} preprocessing selected only {selected.n_vars} of "
                f"the required {fdim} genes"
            )
        selected = raw_adata[:, [*selected.var_names.tolist(), *extra]].copy()
        # This is the historical HBC/MBA supplementation path. Changing it to
        # the DLPFC scaler would change the published training inputs.
        sc.pp.normalize_total(selected, target_sum=1e4)
        sc.pp.log1p(selected)

    fadj = features_construct_graph(selected.X, k=int(params["k"]))
    sadj, _, _ = spatial_construct_graph1(
        selected, radius=int(params["radius"])
    )
    selected.obsm["fadj"] = fadj
    selected.obsm["sadj"] = sadj
    selected.uns["preprocess_spec"] = preprocess_spec(config, seed=seed)

    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(f".{destination.stem}.{os.getpid()}.tmp.h5ad")
    try:
        selected.write(temporary)
        validate_preprocessed(temporary, config=config, seed=seed)
        temporary.replace(destination)
    finally:
        if temporary.exists():
            temporary.unlink()
    validate_preprocessed(destination, config=config, seed=seed)



def prepare_data(config_file=DEFAULT_CONFIG, *, data_root="data", output_file=DEFAULT_OUTPUT,
                 validate_only=False):
    config = Config(config_file)
    destination = Path(output_file)
    if validate_only:
        validate_preprocessed(destination, config=config, seed=config.seed)
    else:
        _prepare_visium_cache(destination, config=config, data_root=Path(data_root), seed=config.seed)
    metadata = {"dataset": dataset, "config_file": str(Path(config_file).resolve()),
                "config_snapshot": Path(config_file).read_text(),
                "preprocess_spec": preprocess_spec(config, seed=config.seed)}
    temporary = destination.with_suffix(".metadata.json.tmp")
    temporary.write_text(json.dumps(metadata, indent=2) + "\n")
    temporary.replace(destination.with_suffix(".metadata.json"))
    return destination


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=DEFAULT_CONFIG)
    parser.add_argument("--data-root", default="data")
    parser.add_argument("--output-file", default=DEFAULT_OUTPUT)
    parser.add_argument("--validate-only", action="store_true")
    args = parser.parse_args()
    print(prepare_data(args.config, data_root=args.data_root,
                       output_file=args.output_file, validate_only=args.validate_only))


if __name__ == "__main__":
    main()
