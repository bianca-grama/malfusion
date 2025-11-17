"""Legacy constants module - now uses configuration system for paths."""
from pathlib import Path
from config import get_config

# Get configuration
cfg = get_config()

# Helper function to get data paths
def _get_data_path(dataset: str = "bitdefender", subpath: str = "") -> Path:
    """Get a data path from config."""
    data_dir = cfg.get_path("paths.data_dir", "data")
    if subpath:
        return data_dir / dataset / subpath
    return data_dir / dataset

# Parquet directory
try:
    PARQUET_DIR = cfg.get_path("paths.datasets.bitdefender.input_parquet_dir")
except (ValueError, KeyError):
    PARQUET_DIR = _get_data_path("bitdefender", "initial_input_parquet_files")

# Feature files
try:
    FEATURES_FILE = cfg.get_path("paths.datasets.bitdefender.features_file")
except (ValueError, KeyError):
    FEATURES_FILE = _get_data_path("bitdefender", "feature_parquet_files/final_best_features_before_trainpy.parquet")

try:
    PRUNED_FEATURES_FILE = cfg.get_path("paths.datasets.bitdefender.pruned_features_file")
except (ValueError, KeyError):
    PRUNED_FEATURES_FILE = _get_data_path("bitdefender", "feature_parquet_files/pruned_features_before_trainpy.parquet")

# Output directories
try:
    OUTPUT_MODEL_FOLDER = cfg.get_path("paths.datasets.bitdefender.training_results_dir")
except (ValueError, KeyError):
    OUTPUT_MODEL_FOLDER = _get_data_path("bitdefender", "training_results/october/2_explainability")

OUTPUT_MODEL_PATH = OUTPUT_MODEL_FOLDER / "malware_family_classifier.joblib"
ANALYZE_FEATURES_OUTPUT_DIR = OUTPUT_MODEL_FOLDER / "analysis_plots_before_calling_trainpy"

# Training settings
RUNNING_ON_GPU = cfg.get("training.use_gpu", True)

# Samples directories for call graph extraction
try:
    samples_dirs = cfg.get("preprocessing.samples_dirs_to_extract_cg", ["samples"])
    # Convert to list if it's a single string
    if isinstance(samples_dirs, str):
        SAMPLES_DIRS_TO_EXTRACT_CG = [samples_dirs]
    else:
        SAMPLES_DIRS_TO_EXTRACT_CG = samples_dirs
except (ValueError, KeyError):
    SAMPLES_DIRS_TO_EXTRACT_CG = ["samples"]

# Convert all Path objects to strings for backward compatibility
PARQUET_DIR = str(PARQUET_DIR)
FEATURES_FILE = str(FEATURES_FILE)
PRUNED_FEATURES_FILE = str(PRUNED_FEATURES_FILE)
OUTPUT_MODEL_FOLDER = str(OUTPUT_MODEL_FOLDER)
OUTPUT_MODEL_PATH = str(OUTPUT_MODEL_PATH)
ANALYZE_FEATURES_OUTPUT_DIR = str(ANALYZE_FEATURES_OUTPUT_DIR)
