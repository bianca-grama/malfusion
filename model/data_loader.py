import os
import re

import pandas as pd


def load_labels(parquet_dir: str, min_confidence: int = 0) -> pd.DataFrame:
    """
    Load all parquet files from `parquet_dir`, concatenate them,
    and filter out labels with confidence < min_confidence.
    """
    dfs = []
    for fname in os.listdir(parquet_dir):
        if fname.endswith(".parquet"):
            path = os.path.join(parquet_dir, fname)
            dfs.append(pd.read_parquet(path))
    df = pd.concat(dfs, ignore_index=True)
    if min_confidence > 0:
        df = df[df.confidence >= min_confidence]
    print(f"[data_loader] Loaded {len(df)} labels (conf>= {min_confidence})")
    return df


def build_manifest(samples_roots: str, arches=("x86", "x64")) -> pd.DataFrame:
    """
    Walk `samples_root`/{arch}, list the files, and keep only those
    whose filenames are exactly 32 hex characters (i.e. an MD5).
    """
    md5_pattern = re.compile(r'^[0-9a-f]{32}$')
    records = []

    for samples_root in samples_roots:
        for arch in arches:
            arch_dir = os.path.join(samples_root, arch)
            print(f"[data_loader] Scanning {arch_dir!r}")
            try:
                for fname in os.listdir(arch_dir):
                    if md5_pattern.match(fname):
                        path = os.path.join(arch_dir, fname)
                        records.append({"md5": fname, "path": path})
            except FileNotFoundError:
                print(f"[data_loader] Warning: directory not found: {arch_dir}")

    df = pd.DataFrame(records)
    print(f"[data_loader] Found {len(df)} samples in all directories")
    return df


def load_all_features(path: str) -> pd.DataFrame:
    """
    Reads the precomputed wide feature parquet and returns it.
    """
    df = pd.read_parquet(path)
    print(f"[data_loader] Loaded {len(df)} rows from {path!r}")
    return df
