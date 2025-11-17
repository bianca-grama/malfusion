import argparse
import os
import re
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import pandas as pd

from config import get_config
from preprocessing.call_graph import extract_call_graph, compute_call_graph_features

MD5_PATTERN = re.compile(r'^[0-9a-f]{32}$')

CALL_GRAPH_FEATURE_NAMES = [
    "num_nodes", "num_edges", "density", "avg_degree", "max_degree",
    "avg_betweenness", "max_betweenness", "avg_closeness",
    "avg_clustering", "diameter", "avg_eigenvector"
]


def gather_samples(roots, arches=("x86", "x64")):
    """
    Walk each root/{arch} and collect (md5, path) for files named as 32-hex MD5.
    Returns a list of dicts.
    """
    samples = []
    for root in roots:
        for arch in arches:
            arch_dir = os.path.join(root, arch)
            if not os.path.isdir(arch_dir):
                continue
            for fname in os.listdir(arch_dir):
                if MD5_PATTERN.match(fname):
                    samples.append({"md5": fname, "path": os.path.join(arch_dir, fname)})
    return samples


def process_sample(sample):
    """
    Extract call graph features for one sample.
    Returns a dict with md5, path, and FEATURES_NAMES.
    """
    md5 = sample["md5"]
    path = sample["path"]
    try:
        cg = extract_call_graph(path)
        feats = compute_call_graph_features(cg)
    except Exception as e:
        print(f"[Error] {md5}: {e}")
        feats = [0.0] * len(CALL_GRAPH_FEATURE_NAMES)
    return {"md5": md5, **dict(zip(CALL_GRAPH_FEATURE_NAMES, feats))}


def main(samples_dirs=None, output_path=None, max_workers=None):
    """
    Extract call graph features from malware samples.
    
    Parameters
    ----------
    samples_dirs : list of str, optional
        Directories containing samples (with x86/ and x64/ subdirectories).
        If None, uses config.
    output_path : str, optional
        Output parquet file path. If None, uses config.
    max_workers : int, optional
        Number of worker threads. If None, uses CPU count.
    """
    cfg = get_config()
    
    # Get samples directories from config if not provided
    if samples_dirs is None:
        samples_dirs = cfg.get("preprocessing.samples_dirs_to_extract_cg", ["samples"])
        if isinstance(samples_dirs, str):
            samples_dirs = [samples_dirs]
    
    # Get output path from config if not provided
    if output_path is None:
        output_path = cfg.get("preprocessing.call_graph_features_output", "call_graph_features.parquet")
    
    # Get max workers
    if max_workers is None:
        max_workers = cfg.get("preprocessing.max_workers.call_graphs", os.cpu_count() or 4)
    
    # 1. Gather sample paths
    samples = gather_samples(samples_dirs)
    total = len(samples)
    print(f"Found {total} samples across provided directories.")
    if total == 0:
        return

    # 2. Process in parallel
    results = []
    count = 0
    print("Starting extraction of call graph features...")
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = {executor.submit(process_sample, s): s for s in samples}
        for future in as_completed(futures):
            sample = futures[future]
            count += 1
            try:
                result = future.result()
            except Exception as e:
                print(f"[Error] processing {sample['md5']}: {e}")
                result = {"md5": sample["md5"], **dict(zip(CALL_GRAPH_FEATURE_NAMES, [0.0] * len(CALL_GRAPH_FEATURE_NAMES)))}
            results.append(result)
            print(f"[{count}/{total}] Processed {sample['md5']} - {total-count} left")

    # 3. Build DataFrame and save to parquet
    df = pd.DataFrame(results)
    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out_path, index=False)
    print(f"Saved call graph features to: {out_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Extract call graph features from malware samples"
    )
    parser.add_argument(
        "--samples-dir",
        type=str,
        nargs="+",
        help="Directories containing samples (with x86/ and x64/ subdirectories). "
             "If not provided, uses config."
    )
    parser.add_argument(
        "--output",
        type=str,
        help="Output parquet file path. If not provided, uses config."
    )
    parser.add_argument(
        "--max-workers",
        type=int,
        help="Number of worker threads. If not provided, uses config or CPU count."
    )
    
    args = parser.parse_args()
    
    main(
        samples_dirs=args.samples_dir,
        output_path=args.output,
        max_workers=args.max_workers
    )