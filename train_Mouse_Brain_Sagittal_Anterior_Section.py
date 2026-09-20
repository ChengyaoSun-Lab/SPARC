"""Independent SPARC training and evaluation for Mouse_Brain_Sagittal_Anterior_Section."""
from __future__ import annotations
import argparse
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
os.environ.setdefault("MPLBACKEND", "Agg")
import numpy as np
import pandas as pd
from config import Config
from generate_data_Mouse_Brain_Sagittal_Anterior_Section import validate_preprocessed

DATASET = "Mouse_Brain_Sagittal_Anterior_Section"
DEFAULT_CONFIG = "config/Mouse_Brain_Sagittal_Anterior_Section.ini"
DEFAULT_CACHE = "generate_data/Mouse_Brain_Sagittal_Anterior_Section/SPARC.h5ad"


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def process_single_dataset(config_file=DEFAULT_CONFIG, cache_file=DEFAULT_CACHE, *,
                           epochs=None, seed=None, gpu_id=None,
                           checkpoint_selection="best_ari", kmeans_n_init="auto",
                           output_dir=None):
    """Train only this dataset using the supplied independent INI."""
    import scipy.sparse as sp
    import scanpy as sc
    import torch
    from sklearn import metrics
    from sklearn.cluster import KMeans

    import train_DLPFC as trainer
    from utils import (
        create_real_embeddings,
        normalize_sparse_matrix,
        sparse_mx_to_torch_sparse_tensor,
    )

    config = Config(config_file)
    validate_preprocessed(Path(cache_file), config=config, seed=config.seed)
    config.epochs = config.epochs + 1 if epochs is None else int(epochs)
    if config.epochs < 1:
        raise ValueError("epochs must be at least 1")
    if seed is not None:
        config.seed = int(seed)
    if gpu_id is not None:
        config.gpu_id = int(gpu_id)
    if checkpoint_selection not in {"best_ari", "last"}:
        raise ValueError("Unknown checkpoint selection")
    destination = Path(output_dir) if output_dir is not None else None
    if destination is not None:
        destination.mkdir(parents=True, exist_ok=False)
    trainer.setup_seed(config)

    adata = sc.read_h5ad(cache_file)
    features = torch.as_tensor(adata.X.toarray() if sp.issparse(adata.X) else np.asarray(adata.X), dtype=torch.float32)
    labels = adata.obs["ground"].astype(str).to_numpy()
    fadj_raw = adata.obsm["fadj"]
    sadj_raw = adata.obsm["sadj"]
    fadj = sparse_mx_to_torch_sparse_tensor(normalize_sparse_matrix(fadj_raw + sp.eye(fadj_raw.shape[0])))
    sadj = sparse_mx_to_torch_sparse_tensor(normalize_sparse_matrix(sadj_raw + sp.eye(sadj_raw.shape[0])))

    device = trainer.resolve_device(config)
    if device.type == "cuda":
        torch.cuda.set_device(device.index if device.index is not None else 0)
    features, sadj, fadj = trainer.move_to_device(device, features, sadj, fadj)
    model, discriminator, optimizer, disc_optimizer, prototype_manager = trainer.setup_model_and_optimizer(
        config
    )
    model.to(device)
    discriminator.to(device)
    prototype_manager.to(device)

    embedding = None
    n_clusters = max(int(pd.Series(labels).nunique()), 1)
    best_ari = -np.inf
    best_nmi = float("nan")
    selected_embedding = selected_predicted = None
    selected_epoch = None
    for epoch in range(config.epochs):
        with torch.no_grad():
            emb_for_disc, *_ = trainer.forward_pass(model, features, sadj, fadj)
        trainer.train_discriminator(
            discriminator, disc_optimizer, model, features, sadj, fadj, config, emb_for_disc
        )
        real_emb = create_real_embeddings(
            features, sadj, fadj, device, config.nhid2,
            seed=config.seed, noise_std=0.0, deterministic=True,
        )
        embedding, *_ = trainer.train_generator(
            model, optimizer, discriminator, features, sadj, fadj, config, real_emb,
            prototype_manager=prototype_manager,
        )
        if checkpoint_selection == "best_ari":
            predicted = KMeans(
                n_clusters=n_clusters, random_state=config.seed, n_init=kmeans_n_init
            ).fit_predict(embedding.detach().cpu().numpy())
            ari = float(metrics.adjusted_rand_score(labels, predicted))
            nmi = float(metrics.normalized_mutual_info_score(
                labels, predicted, average_method="arithmetic"
            ))
            if ari > best_ari:
                best_ari = ari
                best_nmi = nmi
                selected_embedding = embedding.detach().cpu().numpy().copy()
                selected_predicted = predicted.copy()
                selected_epoch = epoch

    if embedding is None:
        raise RuntimeError("No embedding was produced")
    if checkpoint_selection == "last":
        predicted = KMeans(
            n_clusters=n_clusters, random_state=config.seed, n_init=kmeans_n_init
        ).fit_predict(embedding.detach().cpu().numpy())
        ari = float(metrics.adjusted_rand_score(labels, predicted))
        nmi = float(metrics.normalized_mutual_info_score(
            labels, predicted, average_method="arithmetic"
        ))
        selected_embedding = embedding.detach().cpu().numpy().copy()
        selected_predicted = predicted.copy()
        selected_epoch = config.epochs - 1
    else:
        ari, nmi = best_ari, best_nmi
    result = {
        "Model_Name": type(model).__name__,
        "Dataset": DATASET,
        "Seed": config.seed,
        "Condition": "full",
        "ARI_Score": ari,
        "NMI_Score": nmi,
        "Epochs": config.epochs,
        "Checkpoint_Selection": checkpoint_selection,
        "KMeans_N_Init": str(kmeans_n_init),
        "Training_Implementation": "current",
        "N_Spots": int(adata.n_obs),
        "N_Classes": n_clusters,
        "Best_Epoch": selected_epoch,
    }
    if not np.isfinite([ari, nmi]).all():
        raise RuntimeError("Training produced non-finite metrics")
    if destination is not None:
        np.savez_compressed(destination / "selected_outputs.npz",
                            embedding=selected_embedding, predicted_labels=selected_predicted,
                            spot_ids=adata.obs_names.astype(str).to_numpy(dtype=str),
                            manual_labels=labels.astype(str))
        pd.DataFrame([result]).to_csv(destination / "metrics.csv", index=False)
        metadata = {"model_name": result["Model_Name"], "result": result,
                    "config_file": str(Path(config_file).resolve()),
                    "config_snapshot": Path(config_file).read_text(),
                    "effective_config": vars(config), "cache_file": str(Path(cache_file).resolve()),
                    "cache_sha256": sha256_file(cache_file),
                    "note": "Selected training-mode embeddings; no pretrained weights or inference-equivalence claim."}
        (destination / "run_metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    del adata, features, sadj, fadj, model, discriminator, optimizer, disc_optimizer, prototype_manager
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return result



def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=DEFAULT_CONFIG)
    parser.add_argument("--cache-file", default=DEFAULT_CACHE)
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--epochs", type=int, help="Exact epoch count; default preserves legacy INI epochs + 1")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--gpu-id", type=int)
    parser.add_argument("--checkpoint-selection", choices=("best_ari", "last"), default="best_ari")
    parser.add_argument("--kmeans-n-init", default="auto")
    args = parser.parse_args()
    n_init = args.kmeans_n_init if args.kmeans_n_init == "auto" else int(args.kmeans_n_init)
    if n_init != "auto" and n_init < 1:
        parser.error("--kmeans-n-init must be auto or a positive integer")
    output_dir = args.output_dir or str(Path("result") / DATASET / datetime.now().strftime("%Y%m%d-%H%M%S-%f"))
    result = process_single_dataset(
        args.config, args.cache_file, epochs=args.epochs, seed=args.seed,
        gpu_id=args.gpu_id, checkpoint_selection=args.checkpoint_selection,
        kmeans_n_init=n_init,
        output_dir=output_dir)
    print(json.dumps(result, indent=2))
    print(f"Saved results: {output_dir}")


if __name__ == "__main__":
    main()
