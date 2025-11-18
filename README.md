# malfusion

A comprehensive machine learning pipeline for classifying malware samples into families using static analysis features, call graph metrics, and graph embeddings.

## Overview

This project implements a complete end-to-end workflow for malware family classification:

1. **Preprocessing**: Unpack samples and prepare them for analysis
2. **Feature extraction**: Extract static PE features, call graphs, and compute graph embeddings
3. **Feature engineering**: Apply PCA, group imports into categories
4. **Model training**: Train XGBoost classifier
5. **Analysis**: Generate visualizations and analyze model performance and explainability

## Features

- **Static PE feature extraction**: Extracts comprehensive features from PE file headers, sections, imports, and strings
- **Call graph analysis**: Extracts and analyzes call graphs using Radare2
- **Graph embeddings**: Uses Graph2Vec to generate graph embeddings (with optional PCA dimensionality reduction)
- **Import categorization**: Groups API imports into functional categories (file I/O, network, registry, etc.)
- **XGBoost classification**: Trainable classifier with GPU support and grid search capabilities
- **Model explainability**: Permutation importance, feature importance, Partial Dependence Plots (PDP), and analysis visualizations

## Project Structure

```
.
├── config/                           # Configuration system
│   ├── config_loader.py              # Configuration loader with environment variable support
│   ├── config.yaml                   # Active configuration file (not in repo)
│   └── config.yaml.example           # Example configuration file
├── preprocessing/                    # Feature extraction and preprocessing
│   ├── precompute_all_features.py    # Main feature computation pipeline (extract/compute modes)
│   ├── pe_feature_extractor.py       # PE static feature extraction
│   ├── call_graph.py                 # Call graph extraction using Radare2
│   ├── compute_call_graph_features.py # Call graph metrics computation
│   ├── unpack.py                     # Sample unpacking with entropy checking
│   ├── rename_unpacked.py            # Rename unpacked files to MD5 format
│   ├── merge_features.py             # Merge feature chunks into single file
│   ├── apply_pca.py                  # Apply PCA to Graph2Vec embeddings
│   └── group_imports_in_categories.py # Group API imports into functional categories
├── model/                            # Model training and evaluation
│   ├── train.py                      # Main training pipeline
│   ├── pipeline.py                   # Model pipeline definition (StandardScaler + XGBoost)
│   ├── data_loader.py                # Data loading utilities
│   └── visualization.py              # Visualization and explainability tools
├── utils/                            # Utility functions
│   └── path_helper.py                # Python path management utilities
├── requirements.txt                  # Python dependencies
└── data/                             # Data directory (not in repo)
    ├── bitdefender/                  # BitDefender dataset
    ├── bodmas/                       # BODMAS dataset
    └── malimg/                       # MalImg dataset
```

## Installation

### Prerequisites

- Python 3.8+
- Radare2 (for call graph extraction)
- CUDA-capable GPU (optional, for GPU-accelerated training)

### Setup

1. Clone the repository:
```bash
git clone <repository-url>
cd data-collector
```

2. Create a virtual environment:
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

3. Install dependencies:
```bash
pip install -r requirements.txt
```

4. Configure the project:
```bash
cp config/config.yaml.example config/config.yaml
# Edit config/config.yaml with your paths and settings
```

5. Install Radare2:
   - **Linux**: `sudo apt-get install radare2`
   - **macOS**: `brew install radare2`
   - **Windows**: Download from https://rada.re/n/

## Configuration

The project uses a YAML-based configuration system with environment variable overrides. Copy `config/config.yaml.example` to `config/config.yaml` and update the paths for your environment.

### Key configuration options

#### Paths
- **paths.data_dir**: Base directory for datasets
- **paths.samples_dir**: Directory containing unpacked samples
- **paths.datasets**: Dataset-specific paths
- **paths.output_dir**: Output directory for models and results

#### Preprocessing
- **preprocessing.max_workers**: Thread counts for parallel processing (static_features, call_graphs, call_graph_metrics, graph_building)
- **preprocessing.chunk_range**: Default chunk range for processing
- **preprocessing.samples_dirs_to_extract_cg**: List of sample directories for call graph extraction

#### Training
- **training.use_gpu**: Enable/disable GPU training
- **training.use_grid_search**: Enable grid search for hyperparameter tuning
- **training.confidence_threshold**: Minimum confidence threshold for labels
- **training.min_support**: Minimum support for feature filtering
- **training.feature_prune_quantile**: Quantile threshold for feature pruning
- **training.outlier_contamination**: Contamination parameter for outlier detection
- **training.xgboost**: XGBoost hyperparameters

### Path Convention

Paths in `config.yaml` can use the `data_dir/` prefix convention:
- Paths starting with `data_dir/` (e.g., `data_dir/bitdefender/features.parquet`) are resolved relative to `paths.data_dir`
- Other relative paths are resolved relative to the project root
- Absolute paths are used as-is

This allows you to change `data_dir` in one place and all related paths update automatically.

### Environment variables

Override configuration via environment variables with the `MALWARE_CLASSIFIER_` prefix:

```bash
export MALWARE_CLASSIFIER_DATA_DIR=/path/to/data
export MALWARE_CLASSIFIER_SAMPLES_DIR=/path/to/samples
export MALWARE_CLASSIFIER_USE_GPU=true
```

## Usage

### 1. Prepare samples

Ensure you have malware samples organized in the expected directory structure. Samples should be organized by architecture (x86/x64) with MD5-hashed filenames:

```
samples/
├── x86/
│   ├── <md5_hash_1>
│   ├── <md5_hash_2>
│   └── ...
└── x64/
    ├── <md5_hash_1>
    ├── <md5_hash_2>
    └── ...
```

### 2. Unpack Samples

Unpack malware samples (automatically renames unpacked files to MD5 format):

```bash
python preprocessing/unpack.py \
    --samples-dir samples/packed \
    --output-dir samples/unpacked
```

### 3. Extract Features

The feature extraction pipeline has two modes:

#### Extract Mode
Extract static features and call graphs from samples:

```bash
python preprocessing/precompute_all_features.py \
    --mode extract \
    --parquet-dir data/dataset/initial_input_parquet_files \
    --chunk-range "0 to 10" \
    --samples-dir samples/unpacked-samples-0 samples/unpacked-samples-1
```

This creates checkpoints that can be loaded later for additional computations.

#### Compute mode
Load checkpoints and compute additional metrics (call graph features, Graph2Vec embeddings):

```bash
python preprocessing/precompute_all_features.py \
    --mode compute \
    --parquet-dir data/dataset/initial_input_parquet_files \
    --chunk-range "0 to 10" \
    --output all_features_chunk_0_to_10.parquet
```

### 4. Feature engineering

#### Group imports into categories

Group API imports into functional categories (file I/O, network, registry, etc.):

```bash
python preprocessing/group_imports_in_categories.py \
    --input data/dataset/feature_parquet_files/features.parquet \
    --output data/dataset/feature_parquet_files/features_with_categories.parquet
```

#### Apply PCA to Graph2Vec Embeddings

Reduce dimensionality of Graph2Vec embeddings:

```bash
python preprocessing/apply_pca.py \
    --input data/dataset/feature_parquet_files/features.parquet \
    --output data/dataset/feature_parquet_files/features_pca.parquet \
    --fixed-dim 32 \
    --use-fixed-dim
```

### 5. Merge Feature Files

If processing multiple chunks, merge them into a single file:

```bash
python preprocessing/merge_features.py \
    --input-pattern "all_features_chunk_*.parquet" \
    --output data/dataset/feature_parquet_files/all_features.parquet
```

### 6. Train Model

Train the classification model:

```bash
python model/train.py
```

The training script will:
- Load features from the configured path
- Filter by confidence and minimum support
- Remove zero-variance features
- Split into train/test sets
- Remove outliers using Isolation Forest
- Prune features based on correlation
- Train XGBoost classifier (with optional grid search)
- Generate explainability plots
- Save the trained model and results

## Features Extracted

### Static PE Features
- PE header characteristics
- PE section properties
- Import/Export information
- Byte-level statistics
- String patterns
- Opcode frequency

### Call graph features
- Graph metrics:
  - num_nodes, 
  - num_edges
  - density
  - avg_degree
  - max_degree 
  - avg_betweenness 
  - max_betweenness 
  - avg_closeness 
  - avg_clustering 
  - diameter 
  - avg_eigenvector
- Graph2Vec embeddings (128 dimensions by default, can be reduced with PCA)

### Import categories
API imports are grouped into 11 functional categories:
- File I/O
- Networking
- Crypto
- Process
- Registry
- Memory
- Thread
- Time
- Environment
- UI
- others

## Model Architecture

The pipeline uses:
- **StandardScaler**: Feature normalization
- **XGBoost Classifier**: Gradient boosting classifier
  - Supports both CPU and GPU training (configured via `training.use_gpu`)
  - Configurable hyperparameters
  - Optional grid search for hyperparameter tuning

### Training Pipeline Steps

1. **Data loading**: Load features from parquet file
2. **Confidence filtering**: Filter samples by confidence threshold
3. **Support filtering**: Filter classes by minimum support
4. **Zero variance removal**: Remove features with zero variance
5. **Train/Test split**: Stratified split with configurable test size
6. **Outlier detection**: Remove outliers using Isolation Forest
7. **Feature pruning**: Remove unnecessary features
8. **Class filtering**: Remove classes with insufficient samples after outlier removal
9. **Model training**: Train XGBoost with optional grid search
10. **Evaluation**: Compute metrics (accuracy, F1, ROC-AUC, etc.)
11. **Explainability**: Generate importance plots and visualizations

## Explainability

The training pipeline generates several explainability outputs:
- **Permutation Importance**: Feature importance based on permutation
- **XGBoost Feature Importance**: Gain-based feature importance
- **Partial Dependence Plots (PDP)**: For top features

## Troubleshooting

### Missing Radare2
Call graph extraction requires Radare2. Install it:
- **Linux**: `sudo apt-get install radare2`
- **macOS**: `brew install radare2`
- **Windows**: Download from [radare.org](https://www.radare.org/)

### GPU Issues
If GPU training fails, set `training.use_gpu: false` in config:
- XGBoost will automatically fall back to CPU if GPU is unavailable
- Ensure CUDA toolkit and cuDNN are properly installed for GPU support

## Acknowledgments

- **malflow** for call graph generation (https://github.com/attilamester/malflow)
- **Radare2** for reverse engineering capabilities and call graph extraction
- **KarateClub** for graph embedding algorithms (Graph2Vec)
- **XGBoost** for gradient boosting classification
- **pefile** for PE file parsing
- **NetworkX** for graph analysis
