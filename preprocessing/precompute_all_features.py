#!/usr/bin/env python3
"""Extract and compute features from malware samples.

This script supports two modes:
- 'extract': Extract static features and call graphs from samples
- 'compute': Load checkpoints and compute additional metrics and embeddings
"""
import argparse
import pickle
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import networkx as nx
import pandas as pd
from karateclub import Graph2Vec

from config import get_config
from model.data_loader import load_labels, build_manifest
from preprocessing.pe_feature_extractor import PEFeatureExtractor
from preprocessing.call_graph import extract_call_graph
from preprocessing.compute_call_graph_features import (
    CALL_GRAPH_FEATURE_NAMES,
    compute_call_graph_features
)


def gather_manifest(samples_roots):
    """Gather file manifest from sample directories."""
    return build_manifest(samples_roots)


def extract_static(df_manifest, max_workers=8):
    """Extract static PE features from samples."""
    ext = PEFeatureExtractor()
    records = []

    def _task(row):
        feats, import_list = ext._extract_one(row.path)
        feats["md5"] = row.md5
        feats["import_names"] = import_list
        feats["import_str"] = " ".join(import_list)
        return feats

    with ThreadPoolExecutor(max_workers=max_workers) as ex:
        futures = {ex.submit(_task, r): r.md5 for r in df_manifest.itertuples()}
        for fut in as_completed(futures):
            records.append(fut.result())

    return pd.DataFrame(records)


def extract_call_graphs(df_manifest, max_workers=8):
    """Extract call graphs from samples."""
    cg_mapping = {}

    def _task(row):
        cg = extract_call_graph(row.path)
        return row.md5, cg

    with ThreadPoolExecutor(max_workers=max_workers) as ex:
        futures = {ex.submit(_task, r): r.md5 for r in df_manifest.itertuples()}
        for fut in as_completed(futures):
            md5, cg = fut.result()
            cg_mapping[md5] = cg

    return cg_mapping


def extract_callgraph_metrics(df_manifest, cg_mapping, max_workers=6):
    """Extract call graph metrics from pre-computed call graphs."""
    records = []
    count = 0
    total = len(df_manifest)

    def _task(row):
        md5 = row.md5
        cg = cg_mapping.get(md5)
        if not cg:
            print(f'No call graph found for {md5}; using zero features.')
            feats = [0.0] * len(CALL_GRAPH_FEATURE_NAMES)
        else:
            feats = compute_call_graph_features(cg)
        d = dict(zip(CALL_GRAPH_FEATURE_NAMES, feats))
        d['md5'] = md5
        return d

    with ThreadPoolExecutor(max_workers=max_workers) as ex:
        futures = {ex.submit(_task, r): r.md5 for r in df_manifest.itertuples()}
        for fut in as_completed(futures):
            records.append(fut.result())
            count += 1
            print(f"Call graph metrics extraction: {count}/{total} completed")

    return pd.DataFrame(records)


def build_graphs(df_manifest, cg_mapping, max_workers=4):
    """Build NetworkX graphs from call graphs."""
    md5s, graphs = [], []

    def _task(row):
        md5 = row.md5
        cg = cg_mapping.get(md5)
        G = nx.DiGraph()
        if cg:
            for n in cg.nodes.values():
                G.add_node(n.label)
            for src, dst in cg.get_edges():
                G.add_edge(src.label, dst.label)
        H = G.to_undirected()
        mapping = {old: i for i, old in enumerate(H.nodes())}
        return md5, nx.relabel_nodes(H, mapping)

    with ThreadPoolExecutor(max_workers=max_workers) as ex:
        futures = {ex.submit(_task, r): r.md5 for r in df_manifest.itertuples()}
        for fut in as_completed(futures):
            md5, g = fut.result()
            md5s.append(md5)
            graphs.append(g)

    return md5s, graphs


def main(parquet_dir: Path, out_path: Path, chunk_range: str = "0 to 10",
         device_mode: str = "compute", samples_roots: list = None):
    """
    Main function to extract and compute features.
    
    Args:
        parquet_dir: Directory containing input parquet files with labels
        out_path: Output path for final feature parquet file
        chunk_range: Name identifier for this chunk (used for checkpoint paths)
        device_mode: Either 'extract' or 'compute'
        samples_roots: List of sample root directories (required for 'extract' mode)
    """
    cfg = get_config()
    
    # Setup checkpoint paths
    checkpoint_dir = cfg.get_path(
        "preprocessing.checkpoint_dir",
        Path(__file__).parent / "checkpoints" / chunk_range
    )
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    
    static_chkpt_path = checkpoint_dir / "checkpoint_static.parquet"
    cg_pickle_path = checkpoint_dir / "call_graph_mapping.pkl"
    cg_metrics_chkpt_path = checkpoint_dir / "checkpoint_cg_metrics.parquet"
    g2v_emb_path = checkpoint_dir / "checkpoint_g2v.parquet"
    
    # Get worker counts from config
    max_workers_static = cfg.get("preprocessing.max_workers.static_features", 8)
    max_workers_cg = cfg.get("preprocessing.max_workers.call_graphs", 8)
    max_workers_cg_metrics = cfg.get("preprocessing.max_workers.call_graph_metrics", 6)
    max_workers_graph = cfg.get("preprocessing.max_workers.graph_building", 4)
    
    # Load labels from parquet
    df_lbl = load_labels(str(parquet_dir), min_confidence=0)
    print(f"Loaded labels: {len(df_lbl)} entries")

    if device_mode == "extract":
        # Extraction device: extract static features and call graphs
        if not samples_roots:
            raise ValueError("samples_roots must be provided for 'extract' mode")
        
        df_manifest = gather_manifest(samples_roots)
        df_all = pd.merge(df_lbl, df_manifest, on='md5', how='inner')
        print(f"Merged manifest: {len(df_all)} samples")

        print("Extracting static features...")
        df_static = extract_static(df_all, max_workers=max_workers_static)
        df_static.to_parquet(static_chkpt_path, index=False)
        print(f"Saved static checkpoint to: {static_chkpt_path}")

        print("Extracting call graphs...")
        cg_mapping = extract_call_graphs(df_all, max_workers=max_workers_cg)
        with open(cg_pickle_path, "wb") as f:
            pickle.dump(cg_mapping, f, protocol=pickle.HIGHEST_PROTOCOL)
        print(f"Saved call graphs to: {cg_pickle_path}")

    elif device_mode == "compute":
        # Compute device: load checkpoints and compute additional metrics
        if not static_chkpt_path.exists():
            raise FileNotFoundError(f"Static checkpoint not found: {static_chkpt_path}")
        if not cg_pickle_path.exists():
            raise FileNotFoundError(f"Call graph pickle not found: {cg_pickle_path}")

        print(f"Loading static features from checkpoint: {static_chkpt_path}")
        df_static = pd.read_parquet(static_chkpt_path)
        print("Static checkpoint loaded.")

        print(f"Loading call graphs from pickle: {cg_pickle_path}")
        with open(cg_pickle_path, "rb") as f:
            cg_mapping = pickle.load(f)
        print("Call graphs loaded.")

        # Merge static features with labels
        if "md5" not in df_static.columns:
            raise KeyError("Static features do not contain md5 column.")
        df_all = pd.merge(df_lbl, df_static[["md5"]], on="md5", how="inner")
        print(f"Merged: {len(df_all)} samples based on static features and labels")

        # Compute call graph metrics
        print("Computing call graph metrics...")
        df_cg = extract_callgraph_metrics(df_all, cg_mapping, max_workers=max_workers_cg_metrics)
        df_cg.to_parquet(cg_metrics_chkpt_path, index=False)
        print(f"Saved call graph metrics checkpoint to: {cg_metrics_chkpt_path}")

        # Build graphs and compute Graph2Vec embeddings
        print("Building graphs for Graph2Vec...")
        md5s, graphs = build_graphs(df_all, cg_mapping, max_workers=max_workers_graph)
        print(f"Training Graph2Vec on {len(graphs)} graphs...")
        g2v = Graph2Vec(dimensions=128, wl_iterations=5)
        g2v.fit(graphs)
        embs = g2v.get_embedding()

        cols = [f"g2v_{i}" for i in range(embs.shape[1])]
        df_emb = pd.DataFrame(embs, columns=cols)
        df_emb.insert(0, "md5", md5s)
        print("Graph2Vec embeddings generated.")

        df_emb.to_parquet(g2v_emb_path, index=False)
        print(f"Saved Graph2Vec embeddings to: {g2v_emb_path}")

        # Merge all features
        df_final = (
            df_static
            .merge(df_cg, on="md5")
            .merge(df_emb, on="md5")
            .merge(df_lbl[["md5", "family", "confidence"]], on="md5")
        )
        print(f"Final shape: {df_final.shape}")
        df_final.to_parquet(out_path, index=False)
        print(f"Wrote all features to: {out_path}")
    else:
        raise ValueError(f"Unknown device_mode: {device_mode}. Must be 'extract' or 'compute'.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Extract and compute features from malware samples"
    )
    parser.add_argument(
        "--mode",
        choices=["extract", "compute"],
        default="compute",
        help="Device mode: 'extract' to extract features, 'compute' to process checkpoints"
    )
    parser.add_argument(
        "--parquet-dir",
        type=str,
        help="Directory containing input parquet files with labels"
    )
    parser.add_argument(
        "--output",
        type=str,
        help="Output path for final feature parquet file"
    )
    parser.add_argument(
        "--chunk-range",
        type=str,
        default="0 to 10",
        help="Chunk range identifier for checkpoint paths"
    )
    parser.add_argument(
        "--samples-dir",
        type=str,
        nargs="+",
        help="Sample root directories (required for extract mode)"
    )
    
    args = parser.parse_args()
    
    cfg = get_config()
    
    # Get paths from config if not provided
    if args.parquet_dir:
        parquet_dir = Path(args.parquet_dir)
    else:
        parquet_dir = cfg.get_path(
            "paths.datasets.bitdefender.input_parquet_dir",
            Path("data/bitdefender/initial_input_parquet_files")
        )
    
    if args.output:
        out_path = Path(args.output)
    else:
        out_path = Path(f"all_features_chunk_{args.chunk_range}.parquet")
    
    # Get samples directories
    samples_roots = args.samples_dir
    if not samples_roots and args.mode == "extract":
        # Try to get from config
        samples_dir = cfg.get("paths.samples_dir")
        if samples_dir:
            samples_roots = [samples_dir] if isinstance(samples_dir, str) else samples_dir
        else:
            print("Warning: No samples directories provided. Use --samples-dir or set in config.")
    
    main(
        parquet_dir=parquet_dir,
        out_path=out_path,
        chunk_range=args.chunk_range,
        device_mode=args.mode,
        samples_roots=samples_roots
    )
