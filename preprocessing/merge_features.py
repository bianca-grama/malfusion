#!/usr/bin/env python3
"""Merge multiple feature parquet files into a single file."""
import argparse
import glob
from pathlib import Path

import pandas as pd

from config import get_config


def merge_feature_files(input_pattern: str, output_path: Path):
    """
    Merge multiple parquet files matching a pattern into a single file.
    
    Args:
        input_pattern: Glob pattern to match input parquet files
        output_path: Path to save merged output file
    """
    files = glob.glob(str(input_pattern))
    
    if not files:
        raise FileNotFoundError(f"No chunk parquet files found matching pattern: {input_pattern}")

    print(f"Found {len(files)} files. Merging...")

    # Load each parquet file and concatenate them
    dataframes = [pd.read_parquet(f) for f in files]
    df_all = pd.concat(dataframes, ignore_index=True)

    # Save the merged DataFrame to a new parquet file
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df_all.to_parquet(output_path, index=False)

    print(f"Merged {len(files)} files into {output_path}")
    print(f"Total rows: {len(df_all)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Merge feature parquet files")
    parser.add_argument(
        "--input-pattern",
        type=str,
        help="Glob pattern for input files (e.g., 'all_features_chunk_*.parquet')"
    )
    parser.add_argument(
        "--output",
        type=str,
        help="Output parquet file path"
    )
    parser.add_argument(
        "--input-dir",
        type=str,
        default=".",
        help="Directory to search for input files"
    )
    
    args = parser.parse_args()
    
    if args.input_pattern:
        input_pattern = args.input_pattern
    else:
        input_dir = Path(args.input_dir)
        input_pattern = str(input_dir / "all_features_chunk_*.parquet")
    
    if args.output:
        output_path = Path(args.output)
    else:
        input_dir = Path(args.input_dir)
        output_path = input_dir / "all_features.parquet"
    
    merge_feature_files(input_pattern, output_path)