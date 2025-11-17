import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    roc_auc_score,
    classification_report,
)
from sklearn.model_selection import (
    train_test_split,
    StratifiedKFold,
    cross_val_score,
    GridSearchCV,
)
from sklearn.preprocessing import LabelEncoder, label_binarize

from config import get_config
from model.data_loader import load_all_features
from model.pipeline import build_pipeline
from model.visualization import (
    plot_confusion_matrix,
    print_feature_importance_summary,
    generate_explainability_plots,
)

# Load configuration
cfg = get_config()

# Training parameters from config
USE_GRID_SEARCH = cfg.get("training.use_grid_search", False)
FEATURE_PRUNE_QUANTILE = cfg.get("training.feature_prune_quantile", 0.2)
OUTLIER_CONTAMINATION = cfg.get("training.outlier_contamination", 0.01)
CONF_THRESH = cfg.get("training.confidence_threshold", 70)
MIN_SUPPORT = cfg.get("training.min_support", 20)
TEST_SIZE = cfg.get("training.test_size", 0.2)
MAX_CV_SPLITS = cfg.get("training.max_cv_splits", 5)
RANDOM_STATE = cfg.get("training.random_state", 42)
ZERO_VARIANCE_THRESHOLD = float(cfg.get("training.zero_variance_threshold", 1e-8))
MIN_SAMPLES_PER_CLASS = cfg.get("training.min_samples_per_class", 2)
MIN_CV_SPLITS = cfg.get("training.min_cv_splits", 2)

# Paths from config
FEATURES_FILE = str(cfg.get_path("paths.datasets.bitdefender.features_file"))
PRUNED_FEATURES_FILE = str(cfg.get_path("paths.datasets.bitdefender.pruned_features_file"))
OUTPUT_MODEL_FOLDER = cfg.get_path("paths.datasets.bitdefender.training_results_dir")
OUTPUT_MODEL_PATH = str(OUTPUT_MODEL_FOLDER / "malware_family_classifier.joblib")
RUNNING_ON_GPU = cfg.get("training.use_gpu", True)


def load_and_filter_data():
    """
    Load feature data and filter samples by confidence threshold and minimum support.
    
    Returns:
        pd.DataFrame: Filtered dataframe containing samples with confidence >= CONF_THRESH
                     and families with at least MIN_SUPPORT samples.
    """
    df = load_all_features(FEATURES_FILE)
    print(f"Loaded {len(df)} samples across {df['family'].nunique()} families")

    df = df[df.confidence >= CONF_THRESH].reset_index(drop=True)
    counts = df.family.value_counts()
    keep = counts[counts >= MIN_SUPPORT].index
    dropped = set(counts.index) - set(keep)
    if dropped:
        print(
            f"Dropping {len(dropped)} families with <{MIN_SUPPORT} samples: {dropped}"
        )
    df = df[df.family.isin(keep)].reset_index(drop=True)
    print(
        f"After filtering: {len(df)} samples across {df['family'].nunique()} families"
    )
    return df


def prepare_features_and_labels(df):
    """
    Extract features and labels from dataframe, removing zero-variance features.
    
    Args:
        df: DataFrame with columns 'md5', 'family', 'confidence', and feature columns.
    
    Returns:
        tuple: (X, y, feat_names, le) where
            - X: numpy array of feature values
            - y: numpy array of encoded labels
            - feat_names: list of feature names
            - le: fitted LabelEncoder
    """
    df_feat = df.drop(columns=["md5", "family", "confidence"], errors="ignore")
    variances = df_feat.var(numeric_only=True)
    zero_var = variances[variances < ZERO_VARIANCE_THRESHOLD].index.tolist()
    if zero_var:
        print(f"Dropping {len(zero_var)} zero-variance features")
        df_feat.drop(columns=zero_var, inplace=True)

    le = LabelEncoder().fit(df.family)
    y = le.transform(df.family)
    X = df_feat.values
    feat_names = df_feat.columns.tolist()
    print(f"Feature matrix shape: {X.shape}, classes: {len(le.classes_)}")
    return X, y, feat_names, le


def remove_outliers_and_rare_classes(X_train, y_train, X_test, y_test):
    """
    Remove outliers from training set using IsolationForest and drop rare classes.
    
    Uses IsolationForest to identify outliers in the training set and removes them.
    After outlier removal, drops any classes that have fewer than 2 samples.
    
    Args:
        X_train: Training feature matrix
        y_train: Training labels
        X_test: Test feature matrix
        y_test: Test labels
    
    Returns:
        tuple: (X_train, y_train, X_test, y_test) with outliers and rare classes removed
    """
    iso = IsolationForest(
        contamination=OUTLIER_CONTAMINATION, random_state=RANDOM_STATE
    )
    iso.fit(X_train)
    mask = iso.decision_function(X_train) >= 0
    n_out = (~mask).sum()
    if n_out:
        print(f"Dropping {n_out} outliers from training set")
        X_train, y_train = X_train[mask], y_train[mask]
        print(f"After outlier removal -> Train: {len(X_train)}")
        uniq, cnts = np.unique(y_train, return_counts=True)
        rare = uniq[cnts < MIN_SAMPLES_PER_CLASS]
        if len(rare):
            print(
                f"Dropping {len(rare)} classes with <{MIN_SAMPLES_PER_CLASS} train samples: {rare.tolist()}"
            )
            keep_tr = ~np.isin(y_train, rare)
            keep_te = ~np.isin(y_test, rare)
            X_train, y_train = X_train[keep_tr], y_train[keep_tr]
            X_test, y_test = X_test[keep_te], y_test[keep_te]
            print(f"After rare-class drop -> Train: {len(X_train)}  Test: {len(X_test)}")
    return X_train, y_train, X_test, y_test


def setup_cv_and_reencode_labels(X_train, y_train, X_test, y_test, le):
    """
    Setup cross-validation strategy and re-encode labels after class filtering.
    
    Determines the number of CV folds based on the minimum class count in training data.
    Filters out classes with insufficient samples for CV, then re-encodes labels
    to ensure continuous label indices starting from 0.
    
    Args:
        X_train: Training feature matrix
        y_train: Training labels (original encoding)
        X_test: Test feature matrix
        y_test: Test labels (original encoding)
        le: LabelEncoder fitted on original labels
    
    Returns:
        tuple: (X_train, y_train, X_test, y_test, le, cv, n_splits) where
            - All arrays are filtered and re-encoded
            - le: new LabelEncoder fitted on filtered classes
            - cv: StratifiedKFold cross-validator
            - n_splits: number of CV folds
    """
    uniq, cnts = np.unique(y_train, return_counts=True)
    min_count = cnts.min()
    n_splits = max(MIN_CV_SPLITS, min(MAX_CV_SPLITS, min_count))
    print(f"Using {n_splits}-fold CV (min train-class count={min_count})")
    too_few = uniq[cnts < n_splits]
    if len(too_few):
        print(
            f"Dropping {len(too_few)} classes with <{n_splits} train samples: {too_few.tolist()}"
        )
        keep_tr = ~np.isin(y_train, too_few)
        keep_te = ~np.isin(y_test, too_few)
        X_train, y_train = X_train[keep_tr], y_train[keep_tr]
        X_test, y_test = X_test[keep_te], y_test[keep_te]
        print(f"After drop -> Train: {len(X_train)}  Test: {len(X_test)}")

    orig_cls = le.classes_
    y_train_str = orig_cls[y_train]
    y_test_str = orig_cls[y_test]
    le = LabelEncoder().fit(y_train_str)
    y_train = le.transform(y_train_str)
    mask_test = np.isin(y_test_str, le.classes_)
    if not mask_test.all():
        missing = sorted(set(y_test_str[~mask_test]))
        print(f"Dropping {len(missing)} unseen test-class samples: {missing}")
        X_test = X_test[mask_test]
        y_test_str = y_test_str[mask_test]
    y_test = le.transform(y_test_str)
    print(f"Re-encoded labels -> {len(le.classes_)} classes")

    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=RANDOM_STATE)
    return X_train, y_train, X_test, y_test, le, cv, n_splits


def run_baseline_cv(X_train, y_train, cv, n_splits):
    """
    Run baseline cross-validation on full feature set to establish performance baseline.
    
    Args:
        X_train: Training feature matrix
        y_train: Training labels
        cv: Cross-validation splitter
        n_splits: Number of CV folds (for logging)
    """
    pipe = build_pipeline()
    print(f"Running {n_splits}-fold CV (macro-F1) on full feature set...")
    cv_scores = cross_val_score(
        pipe, X_train, y_train, cv=cv, scoring="f1_macro", n_jobs=-1
    )
    print("  per-fold macro-F1:", np.round(cv_scores, 4))
    print(
        "  mean±std       :",
        np.round(cv_scores.mean(), 4),
        "±",
        np.round(cv_scores.std(), 4),
    )


def train_model_with_hyperparameter_search(X_train, y_train, cv, n_splits):
    """
    Train model with optional grid search or manual hyperparameters.
    
    If USE_GRID_SEARCH is True, performs GridSearchCV. Otherwise, uses manual
    hyperparameters. Handles GPU-specific settings when RUNNING_ON_GPU is True.
    
    Args:
        X_train: Training feature matrix
        y_train: Training labels
        cv: Cross-validation splitter
        n_splits: Number of CV folds (for logging)
    
    Returns:
        tuple: (best_model, manual_params, grid_search) where
            - best_model: Trained pipeline (best from grid search or manually configured)
            - manual_params: Dictionary of manual hyperparameters
            - grid_search: GridSearchCV object if used, None otherwise
    """
    pipe = build_pipeline()
    gs = None
    best = None
    
    manual = {
        "clf__tree_method": "hist",
        "clf__device": "cuda",
        "clf__n_estimators": cfg.get("training.xgboost.n_estimators", 300),
        "clf__max_depth": cfg.get("training.xgboost.max_depth", 10),
        "clf__learning_rate": cfg.get("training.xgboost.learning_rate", 0.1),
        "clf__subsample": cfg.get("training.xgboost.subsample", 0.8),
        "clf__colsample_bytree": cfg.get("training.xgboost.colsample_bytree", 0.8),
    }
    if RUNNING_ON_GPU:
        manual["clf__tree_method"] = "hist"
        manual["clf__device"] = "cuda"

    if USE_GRID_SEARCH:
        param_grid = {
            "clf__tree_method": ["hist"],
            "clf__device": ["cuda"],
            "clf__n_estimators": cfg.get("training.grid_search.n_estimators", [100, 200, 300, 500]),
            "clf__max_depth": cfg.get("training.grid_search.max_depth", [1, 3, 6, 10, 12]),
            "clf__learning_rate": cfg.get("training.grid_search.learning_rate", [0.1, 0.01]),
            "clf__subsample": cfg.get("training.grid_search.subsample", [0.8, 1.0]),
            "clf__colsample_bytree": cfg.get("training.grid_search.colsample_bytree", [0.8, 1.0]),
        }
        if RUNNING_ON_GPU:
            param_grid["clf__tree_method"] = ["hist"]
            param_grid["clf__device"] = ["cuda"]

        print(f"\n GridSearchCV ({n_splits}-fold) macro-F1...")
        gs = GridSearchCV(
            pipe, param_grid, cv=cv, scoring="f1_macro", n_jobs=-1, verbose=2
        )
        gs.fit(X_train, y_train)
        best = gs.best_estimator_
        print(f"Best params: {gs.best_params_}")
        print(f"Best CV f1_macro: {gs.best_score_:.4f}")
    else:
        print("\n Skipping GridSearchCV; using manual params:")
        print("       ", manual)
        pipe.set_params(**manual)
        best = pipe
        best.fit(X_train, y_train)
    return best, manual, gs


def prune_features_and_retrain_model(X_train, y_train, X_test, feat_names, best_model, manual_params, grid_search):
    """
    Prune low-importance features and retrain the model on the pruned feature set.
    
    Uses feature importance from the current model to identify features below the
    FEATURE_PRUNE_QUANTILE threshold. Removes these features from both training and
    test sets, saves the pruned training set to PRUNED_FEATURES_FILE, and retrains the model
    on the reduced feature set using the same hyperparameters.
    
    Args:
        X_train: Training feature matrix
        y_train: Training labels
        X_test: Test feature matrix
        feat_names: List of feature names
        best_model: Trained pipeline model
        manual_params: Dictionary of manual hyperparameters (used if grid_search is None)
        grid_search: GridSearchCV object if used, None otherwise
    
    Returns:
        tuple: (X_train, y_train, X_test, feat_names, imp_df, best_model) where
            - All arrays are pruned to keep only high-importance features
            - feat_names: Updated list of feature names (pruned)
            - imp_df: DataFrame with feature importances from retrained model
            - best_model: Retrained pipeline on pruned features
    """
    clf = best_model.named_steps["clf"]
    imp = clf.feature_importances_
    imp_df = (
        pd.DataFrame({"feature": feat_names, "importance": imp})
        .sort_values("importance", ascending=False)
        .reset_index(drop=True)
    )

    cut = imp_df.importance.quantile(FEATURE_PRUNE_QUANTILE)
    low_feats = imp_df.loc[imp_df.importance < cut, "feature"].tolist()
    if low_feats:
        print(
            f"Pruning {len(low_feats)} low-importance features (<{FEATURE_PRUNE_QUANTILE * 100:.0f}th pct)"
        )
        keep_idx = [i for i, f in enumerate(feat_names) if f not in low_feats]
        X_train = X_train[:, keep_idx]
        X_test = X_test[:, keep_idx]
        feat_names = [feat_names[i] for i in keep_idx]

        df_train = pd.DataFrame(X_train, columns=feat_names)
        df_train.to_parquet(PRUNED_FEATURES_FILE, index=False)

        final_params = (
            grid_search.best_params_ if (USE_GRID_SEARCH and grid_search is not None) else manual_params
        )
        best_model = build_pipeline().set_params(**final_params).fit(X_train, y_train)

        imp = best_model.named_steps["clf"].feature_importances_
        imp_df = (
            pd.DataFrame({"feature": feat_names, "importance": imp})
            .sort_values("importance", ascending=False)
            .reset_index(drop=True)
        )
        print(f"Re-trained on pruned set -> X_train.shape={X_train.shape}")
    return X_train, y_train, X_test, feat_names, imp_df, best_model


def evaluate_model_on_test_set(best_model, X_test, y_test):
    """
    Evaluate trained model on test set and print comprehensive metrics.
    
    Computes accuracy, balanced accuracy, F1 scores (micro, macro, weighted),
    ROC-AUC (if probability scores available), and per-class classification report.
    
    Args:
        best_model: Trained pipeline model
        X_test: Test feature matrix
        y_test: Test labels
    
    Returns:
        np.ndarray: Predicted labels for test set
    """
    print("\n Evaluating on hold-out test set...")
    y_pred = best_model.predict(X_test)
    y_score = best_model.predict_proba(X_test) if hasattr(best_model, "predict_proba") else None

    acc = accuracy_score(y_test, y_pred)
    bal_acc = balanced_accuracy_score(y_test, y_pred)
    f1_micro = f1_score(y_test, y_pred, average="micro", zero_division=0)
    f1_macro = f1_score(y_test, y_pred, average="macro", zero_division=0)
    f1_weight = f1_score(y_test, y_pred, average="weighted", zero_division=0)

    print("\n=== SUMMARY METRICS ===")
    print(f"Accuracy          : {acc:.4f}")
    print(f"Balanced Accuracy : {bal_acc:.4f}")
    print(f"F1 (micro)        : {f1_micro:.4f}")
    print(f"F1 (macro)        : {f1_macro:.4f}")
    print(f"F1 (weighted)     : {f1_weight:.4f}")

    # ROC-AUC (OvR), if available
    if y_score is not None:
        try:
            cls = best_model.named_steps["clf"].classes_
            y_bin = label_binarize(y_test, classes=cls)
            roc = roc_auc_score(y_bin, y_score, average="macro", multi_class="ovr")
            print(f"ROC-AUC (OvR)     : {roc:.4f}")
        except Exception as e:
            print(f"Warning: unable to compute ROC-AUC: {e}")

    print("\n=== CLASSIFICATION REPORT ===")
    print(classification_report(y_test, y_pred, zero_division=0))
    return y_pred


def save_trained_model(best_model, le):
    """
    Save trained model pipeline and label encoder to disk.
    
    Args:
        best_model: Trained pipeline model
        le: LabelEncoder used for encoding labels
    """
    joblib.dump({"pipeline": best_model, "label_encoder": le}, OUTPUT_MODEL_PATH)
    print(f"\n Saved pipeline + encoder to {OUTPUT_MODEL_PATH!r}")


def main():
    """
    Main training pipeline for malware family classification.
    
    Orchestrates the complete training workflow:
    1. Load and filter data
    2. Prepare features and labels
    3. Train-test split
    4. Remove outliers and rare classes
    5. Setup cross-validation and re-encode labels
    6. Run baseline cross-validation
    7. Train model with hyperparameter search
    8. Prune features and retrain model
    9. Evaluate on test set
    10. Generate visualizations and explainability plots
    11. Save trained model
    """
    # 1. Load and filter data
    df = load_and_filter_data()

    # 2. Prepare features and labels
    X, y, feat_names, le = prepare_features_and_labels(df)

    # 3. Hold-out split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, stratify=y, random_state=RANDOM_STATE
    )
    print(f"Split -> Train: {len(X_train)}  Test: {len(X_test)}")

    # 4. Remove outliers and rare classes
    X_train, y_train, X_test, y_test = remove_outliers_and_rare_classes(
        X_train, y_train, X_test, y_test
    )

    # 5. Setup CV and re-encode labels
    X_train, y_train, X_test, y_test, le, cv, n_splits = setup_cv_and_reencode_labels(
        X_train, y_train, X_test, y_test, le
    )

    # 6. Run baseline CV
    run_baseline_cv(X_train, y_train, cv, n_splits)

    # 7. Train model with hyperparameter search
    best_model, manual_params, grid_search = train_model_with_hyperparameter_search(
        X_train, y_train, cv, n_splits
    )

    # 8. Prune low-importance features and retrain model
    X_train, y_train, X_test, feat_names, imp_df, best_model = prune_features_and_retrain_model(
        X_train, y_train, X_test, feat_names, best_model, manual_params, grid_search
    )

    # 9. Evaluate model on test set
    y_pred = evaluate_model_on_test_set(best_model, X_test, y_test)

    # 10. Plot confusion matrix
    plot_confusion_matrix(y_test, y_pred, le)

    # 11. Print feature importance summary
    print_feature_importance_summary(imp_df)

    # 12. Generate explainability plots
    generate_explainability_plots(
        best_model, X_test, y_test, feat_names, imp_df, y_train, le
    )

    # 13. Save trained model
    save_trained_model(best_model, le)


if __name__ == "__main__":
    main()
