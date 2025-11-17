#!/usr/bin/env python3
"""Apply PCA to Graph2Vec embeddings for dimensionality reduction."""
import argparse
from pathlib import Path

import pandas as pd
from sklearn.decomposition import PCA

from config import get_config


def apply_pca_to_g2v(
    input_path: Path,
    output_path: Path,
    use_fixed_dim: bool = True,
    fixed_dim: int = 32,
    variance_threshold: float = 0.95,
    random_state: int = 42
):
    """
    Apply PCA to Graph2Vec embeddings.
    
    Args:
        input_path: Path to input parquet file with g2v features
        output_path: Path to save output parquet file
        use_fixed_dim: If True, use fixed dimension; if False, use variance threshold
        fixed_dim: Fixed dimension for PCA (if use_fixed_dim is True)
        variance_threshold: Variance threshold for PCA (if use_fixed_dim is False)
        random_state: Random state for PCA
    """
    df = pd.read_parquet(input_path)
    print(f"Loaded: {df.shape}")

    g2v_cols = [col for col in df.columns if col.startswith("g2v_")]
    if not g2v_cols:
        raise ValueError("No g2v_ columns found in dataset!")

    X_g2v = df[g2v_cols].values

    if use_fixed_dim:
        pca = PCA(n_components=fixed_dim, random_state=random_state)
    else:
        pca = PCA(n_components=variance_threshold, svd_solver="full", random_state=random_state)

    X_reduced = pca.fit_transform(X_g2v)

    print(f"Reduced Graph2Vec shape: {X_reduced.shape}")

    pca_cols = [f"g2v_pca_{i}" for i in range(X_reduced.shape[1])]
    df_pca = pd.DataFrame(X_reduced, columns=pca_cols)
    df_pca.index = df.index

    df.drop(columns=g2v_cols, inplace=True)
    df_final = pd.concat([df, df_pca], axis=1)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    df_final.to_parquet(output_path, index=False)
    print(f"Saved reduced features to: {output_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Apply PCA to Graph2Vec embeddings")
    parser.add_argument(
        "--input",
        type=str,
        help="Input parquet file path"
    )
    parser.add_argument(
        "--output",
        type=str,
        help="Output parquet file path"
    )
    parser.add_argument(
        "--use-fixed-dim",
        action="store_true",
        default=None,
        help="Use fixed dimension (overrides config)"
    )
    parser.add_argument(
        "--fixed-dim",
        type=int,
        help="Fixed dimension for PCA (overrides config)"
    )
    parser.add_argument(
        "--variance-threshold",
        type=float,
        help="Variance threshold for PCA (overrides config)"
    )
    parser.add_argument(
        "--random-state",
        type=int,
        help="Random state for PCA (overrides config)"
    )
    
    args = parser.parse_args()
    
    cfg = get_config()
    
    if args.input:
        input_path = Path(args.input)
    else:
        input_path = cfg.get_path("paths.datasets.bitdefender.features_file")

    if args.output:
        output_path = Path(args.output)
    else:
        input_stem = input_path.stem
        output_path = input_path.parent / f"pca_on_g2v_fixed_32_{input_stem}.parquet"
    
    use_fixed_dim = args.use_fixed_dim
    if use_fixed_dim is None:
        use_fixed_dim = cfg.get("preprocessing.pca.use_fixed_dim", True)
    
    fixed_dim = args.fixed_dim or cfg.get("preprocessing.pca.fixed_dim", 32)
    variance_threshold = args.variance_threshold or cfg.get("preprocessing.pca.variance_threshold", 0.95)
    random_state = args.random_state or cfg.get("preprocessing.pca.random_state", 42)
    
    apply_pca_to_g2v(
        input_path=input_path,
        output_path=output_path,
        use_fixed_dim=use_fixed_dim,
        fixed_dim=fixed_dim,
        variance_threshold=variance_threshold,
        random_state=random_state
    )
