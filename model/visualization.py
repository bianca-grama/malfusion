"""
Visualization and analysis utilities for model evaluation.

This module provides functions for generating visualizations and analysis outputs
after model training, including confusion matrices, feature importance summaries,
and explainability plots (permutation importance, XGBoost gain, partial dependence plots).
"""

from __future__ import annotations

import os
import re
import warnings
from typing import Iterable, Optional, List

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.inspection import permutation_importance, PartialDependenceDisplay
from sklearn.metrics import confusion_matrix
from sklearn.pipeline import Pipeline

from config import get_config

cfg = get_config()
OUTPUT_MODEL_FOLDER = cfg.get_path("paths.datasets.bitdefender.training_results_dir")


def _get_preprocessor_and_estimator(pipeline: Pipeline):
    """
    Split a fitted sklearn Pipeline into (preprocessor, final_estimator).
    Assumes the last step is the classifier.
    """
    if not isinstance(pipeline, Pipeline):
        raise ValueError("Expected a fitted scikit-learn Pipeline.")
    if len(pipeline.steps) < 1:
        raise ValueError("Pipeline has no steps.")
    preproc = None
    if len(pipeline.steps) > 1:
        preproc = Pipeline(pipeline.steps[:-1])
    estimator = pipeline.steps[-1][1]
    return preproc, estimator


def _transform_with_preproc(preproc: Optional[Pipeline], X):
    """Apply preprocessing pipeline if present; otherwise return X."""
    if preproc is None:
        return X
    return preproc.transform(X)


def _safe_feature_names(
        feat_names: Optional[Iterable[str]],
        n_features: int,
        preproc: Optional[Pipeline] = None,
) -> List[str]:
    """
    Build a robust list of feature names:
    1) Use feat_names if length matches n_features.
    2) Try preproc.get_feature_names_out().
    3) Fallback to generic names f0..f{n-1}.
    """
    if feat_names is not None:
        feat_names = list(feat_names)
        if len(feat_names) == n_features:
            return feat_names

    if preproc is not None:
        try:
            out = preproc.get_feature_names_out()
            out = list(out)
            if len(out) == n_features:
                return out
        except Exception:
            pass

    return [f"f{i}" for i in range(n_features)]


def _save_fig(path: str, tight: bool = True, dpi: int = 150):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    if tight:
        plt.tight_layout()
    plt.savefig(path, dpi=dpi)
    plt.close()


def _booster_from_pipeline(pipeline):
    """Extract the xgboost Booster from a sklearn Pipeline or XGBClassifier."""
    try:
        # sklearn Pipeline case: last step named 'clf'
        clf = pipeline.named_steps.get("clf", pipeline)
    except Exception:
        clf = pipeline
    booster = getattr(clf, "get_booster", None)
    if booster is None:
        raise ValueError("The provided pipeline/classifier does not expose get_booster(). "
                         "Ensure you're using xgboost.XGBClassifier.")
    return clf.get_booster()


def _map_f_indices_to_names(score_dict, feat_names):
    """
    score_dict: from booster.get_score(importance_type='gain'), keys like 'f0','f12',...
    feat_names: list of real feature names in the same order model was trained on
    returns: dict {real_feature_name: gain}
    """
    mapped = {}
    for k, v in score_dict.items():
        # Keys may already be real names if booster.feature_names set correctly.
        if k.startswith("f") and k[1:].isdigit():
            idx = int(k[1:])
            if 0 <= idx < len(feat_names):
                mapped[feat_names[idx]] = v
            else:
                warnings.warn(
                    f"Skipping importance key '{k}' (index {idx}) out of bounds for feat_names size {len(feat_names)}")
        else:
            # Already a real name
            mapped[k] = v
    return mapped


def plot_confusion_matrix(y_test, y_pred, le):
    """
    Plot and save confusion matrix heatmap for all classes and top N classes.
    
    Creates confusion matrices for all classes and for the top N most frequent
    classes in the test set. Saves heatmap visualization to file.
    
    Args:
        y_test: True test labels
        y_pred: Predicted labels
        le: LabelEncoder for converting class indices to names
    """
    print("=== CONFUSION MATRIX FOR ALL CLASSES ===")
    cm = confusion_matrix(y_test, y_pred)
    print(cm)
    
    top_n_classes = cfg.get("training.evaluation.confusion_matrix.top_n_classes", 20)
    print(f"=== CONFUSION MATRIX FOR TOP {top_n_classes} CLASSES ===")
    
    test_class_counts = pd.Series(y_test).value_counts()
    top_classes = test_class_counts.head(top_n_classes).index.tolist()
    
    mask_top = np.isin(y_test, top_classes)
    y_test_top = y_test[mask_top]
    y_pred_top = y_pred[mask_top]
    
    cm = confusion_matrix(y_test_top, y_pred_top, labels=top_classes)
    top_class_labels = le.inverse_transform(top_classes)
    print(cm)
    
    figsize = cfg.get("training.evaluation.confusion_matrix.figsize", [12, 10])
    dpi = cfg.get("training.evaluation.confusion_matrix.dpi", 300)
    fig, ax = plt.subplots(figsize=figsize)
    sns.heatmap(
        cm,
        cmap="Blues",
        annot=True,
        fmt="d",
        xticklabels=top_class_labels,
        yticklabels=top_class_labels,
        square=True,
        linewidths=0.5,
        linecolor='gray',
        ax=ax
    )
    ax.set_title(f"Heatmap matrice de confuzie (Top {top_n_classes} clase)")
    ax.set_xlabel("Etichete prezise")
    ax.set_ylabel("Etichete reale")
    plt.xticks(rotation=90)
    plt.yticks(rotation=0)
    plt.tight_layout()
    
    cm_filename = f"{OUTPUT_MODEL_FOLDER}/analysis_plots_after_trainpy/confusion_matrix.png"
    os.makedirs(os.path.dirname(cm_filename), exist_ok=True)
    plt.savefig(cm_filename, dpi=dpi)
    print(f"Confusion matrix heatmap saved to {cm_filename}")
    plt.close()


def print_feature_importance_summary(imp_df):
    """
    Print summary of top and bottom feature importances.
    
    Args:
        imp_df: DataFrame with columns 'feature' and 'importance', sorted by importance
    """
    top_n = cfg.get("training.evaluation.feature_importance.top_n", 10)
    bottom_n = cfg.get("training.evaluation.feature_importance.bottom_n", 10)
    
    print(f"\nTop-{top_n} feature importances:")
    print(imp_df.head(top_n).to_string(index=False))
    print(f"\nBottom-{bottom_n} feature importances:")
    print(imp_df.tail(bottom_n).to_string(index=False))


def plot_permutation_importance(
        pipeline: Pipeline,
        X_test,
        y_test,
        feat_names: Optional[Iterable[str]],
        out_path: str,
        n_repeats: int = 10,
        random_state: int = 42,
        top_n: int = 20,
) -> None:
    """
    Plot model-agnostic permutation importance on the FULL pipeline.
    Works for multi-class; defaults to accuracy scoring.

    Parameters
    ----------
    pipeline : fitted sklearn Pipeline
        The same pipeline used for inference.
    X_test, y_test : array-like
        Hold-out data for importance computation.
    feat_names : list[str] or None
        Names for features AFTER preprocessing.
        If None or mismatched, generic names will be used.
    out_path : str
        Path to save the PNG.
    n_repeats : int
        Repeats per feature (speed vs variance).
    random_state : int
        Seed for reproducibility.
    top_n : int
        Top-N features to display.
    """
    if not hasattr(pipeline, "predict"):
        raise ValueError("Expected a fitted pipeline with a predict method.")

    # Compute permutation importance on the full pipeline
    result = permutation_importance(
        pipeline,
        X_test,
        y_test,
        n_repeats=n_repeats,
        random_state=random_state,
        n_jobs=-1,
    )

    # Resolve feature names vs transformed dimensionality
    preproc, _ = _get_preprocessor_and_estimator(pipeline)
    XT = _transform_with_preproc(preproc, X_test)
    n_features = XT.shape[1]
    fnames = _safe_feature_names(feat_names, n_features=n_features, preproc=preproc)

    importances_mean = result.importances_mean
    importances_std = result.importances_std

    # Sort + top-N
    order = np.argsort(importances_mean)[::-1][: min(top_n, len(importances_mean))]

    plt.figure(figsize=(9, max(4, 0.35 * len(order))))
    plt.barh(
        np.array(fnames)[order][::-1],
        importances_mean[order][::-1],
        xerr=importances_std[order][::-1],
    )
    plt.xlabel("Mean permutation importance")
    plt.title("Permutation importance (pipeline, test set)")
    _save_fig(out_path)


def plot_xgb_gain_importance(pipeline, feat_names, out_path, top_n=30, figsize=(8, 6), dpi=200, save_csv=True):
    """
    Plot XGBoost 'gain' feature importance with REAL feature names.

    Parameters
    ----------
    pipeline : sklearn Pipeline or XGBClassifier (already fitted)
    feat_names : list[str]
        Feature names in the exact order fed to the classifier (after any pruning).
    out_path : str
        PNG output path.
    top_n : int
        Number of top features to display.
    figsize : tuple
        Figure size.
    dpi : int
        Output resolution.
    save_csv : bool
        If True, also writes a CSV next to the plot with the full sorted importances.
    """
    booster = _booster_from_pipeline(pipeline)

    booster_names = getattr(booster, "feature_names", None)
    score = booster.get_score(importance_type="gain")  # dict: { 'f12': gain, ... } or {real_name: gain}

    if booster_names and len(booster_names) == len(feat_names) and all(isinstance(n, str) for n in booster_names):
        if all(re.match(r"^f\d+$", k) for k in score.keys()):
            name_map = {f"f{i}": booster_names[i] for i in range(len(booster_names))}
            score_named = {name_map[k]: v for k, v in score.items() if k in name_map}
        else:
            score_named = score.copy()
    else:
        score_named = _map_f_indices_to_names(score, feat_names)

    if not score_named:
        warnings.warn("No gain-based feature importance found; fallback to clf.feature_importances_.")
        try:
            clf = pipeline.named_steps.get("clf", pipeline)
            importances = getattr(clf, "feature_importances_", None)
            if importances is None:
                warnings.warn("No feature_importances_ available either; skipping plot.")
                return
            df = pd.DataFrame({"feature": feat_names, "gain": importances})
        except Exception:
            return
    else:
        df = pd.DataFrame(list(score_named.items()), columns=["feature", "gain"])

    df = df.sort_values("gain", ascending=False).reset_index(drop=True)
    top = df.head(top_n).iloc[::-1]  # reverse for horizontal bar

    fig, ax = plt.subplots(figsize=figsize)
    ax.barh(top["feature"], top["gain"])
    ax.set_xlabel("XGBoost gain (information contributed)")
    ax.set_ylabel("Feature")
    ax.set_title(f"Top-{min(top_n, len(df))} features by XGBoost gain")
    plt.tight_layout()
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    plt.savefig(out_path, dpi=dpi)
    plt.close(fig)

    if save_csv:
        csv_path = os.path.splitext(out_path)[0] + ".csv"
        df.to_csv(csv_path, index=False)
        print(f"Saved XGB gain importances to: {out_path} and {csv_path}")
    else:
        print(f"Saved XGB gain importance plot to: {out_path}")


def plot_pdp_for_top_features(
        pipeline,
        X,
        feat_names=None,  # list of transformed feature names (post-pruning)
        out_dir="pdp_plots",
        top_features=None,  # list of feature *names* (preferred) or indices
        target=None,  # REQUIRED for multiclass: class index in estimator.classes_
        grid_resolution=20,
        dpi=150,
):
    """
    Plot 1D Partial Dependence for a set of important features in a *multiclass* pipeline.

    Parameters
    ----------
    pipeline : sklearn Pipeline
        Your fitted pipeline (preprocessing + classifier).
    X : array-like or DataFrame
        Data to compute PDP on (e.g., X_test).
    feat_names : list[str] | None
        Names of transformed features (must match what the classifier sees).
        If None, the function tries pipeline[:-1].get_feature_names_out().
    out_dir : str
        Folder to write PNGs into.
    top_features : list[str|int]
        Features to plot (prefer names). Names are mapped to indices; ints are used as-is.
    target : int
        Class index for which to compute PDP (required in multiclass).
    grid_resolution : int
        PDP grid resolution.
    dpi : int
        Output figure DPI.
    """
    from sklearn.pipeline import Pipeline as SkPipeline

    if top_features is None or len(top_features) == 0:
        raise ValueError("Provide 'top_features' (e.g., the top-10 from your importance ranking).")

    # Ensure target provided (needed for multiclass PDP)
    clf = pipeline.steps[-1][1]
    if target is None:
        try:
            _ = clf.classes_
        except Exception:
            pass
        raise ValueError("For multiclass PDP you must pass 'target' (class index in estimator.classes_).")

    # Resolve transformed feature names (post-preprocessing)
    os.makedirs(out_dir, exist_ok=True)
    preproc = None if len(pipeline.steps) == 1 else SkPipeline(pipeline.steps[:-1])

    if feat_names is None:
        try:
            feat_names = list(preproc.get_feature_names_out())  # type: ignore[attr-defined]
        except Exception as e:
            raise RuntimeError(
                "feat_names not provided and preprocessor does not expose get_feature_names_out(). "
                "Pass the transformed feature names you used to build imp_df."
            ) from e
    else:
        feat_names = list(feat_names)

    name_to_idx = {n: i for i, n in enumerate(feat_names)}

    # Map requested features (names or indices) to valid indices
    feature_indices = []
    resolved_names = []
    for f in top_features:
        if isinstance(f, str):
            if f not in name_to_idx:
                # try a relaxed match (common when pipelines rename columns)
                candidates = [n for n in feat_names if n == f or n.endswith(f)]
                if not candidates:
                    print(f"[WARN] PDP: feature name not found -> {f!r}; skipping.")
                    continue
                f_idx = name_to_idx[candidates[0]]
                feature_indices.append(f_idx)
                resolved_names.append(candidates[0])
            else:
                f_idx = name_to_idx[f]
                feature_indices.append(f_idx)
                resolved_names.append(f)
        else:
            f_idx = int(f)
            if 0 <= f_idx < len(feat_names):
                feature_indices.append(f_idx)
                resolved_names.append(feat_names[f_idx])
            else:
                print(f"[WARN] PDP: invalid feature index {f_idx}; skipping.")

    if not feature_indices:
        raise ValueError("No valid features resolved for PDP.")

    # Helper for safe filenames
    def _safe(s: str) -> str:
        s = re.sub(r"[^\w\-.]+", "_", s)
        return s[:80]

    for idx, fname in zip(feature_indices, resolved_names):
        try:
            _ = PartialDependenceDisplay.from_estimator(
                pipeline,
                X,
                features=[idx],
                target=target,  # <- multiclass target (class index)
                grid_resolution=grid_resolution,
                kind="average",
            )
            plt.title(f"PDP: {fname}")
            plt.tight_layout()
            out_path = os.path.join(out_dir, f"pdp_{idx:04d}_{_safe(fname)}__cls_{target}.png")
            plt.savefig(out_path, dpi=dpi)
            plt.close()
        except Exception as e:
            print(f"[WARN] PDP failed for feature {idx} ({fname}): {e}")


def generate_explainability_plots(best_model, X_test, y_test, feat_names, imp_df, y_train, le):
    """
    Generate comprehensive explainability plots: permutation importance, XGBoost gain, and PDP.
    
    Creates three types of explainability visualizations:
    1. Permutation importance (model-agnostic)
    2. XGBoost gain importance (model-specific)
    3. Partial dependence plots for top features
    
    Args:
        best_model: Trained pipeline model
        X_test: Test feature matrix
        y_test: Test labels
        feat_names: List of feature names (after pruning)
        imp_df: DataFrame with feature importances
        y_train: Training labels (for determining majority class)
        le: LabelEncoder for class names
    """
    perm_n_repeats = cfg.get("training.evaluation.permutation_importance.n_repeats", 10)
    perm_top_n = cfg.get("training.evaluation.permutation_importance.top_n", 20)
    plot_permutation_importance(
        pipeline=best_model,
        X_test=X_test,
        y_test=y_test,
        feat_names=feat_names,
        out_path=os.path.join(OUTPUT_MODEL_FOLDER, "perm_importance.png"),
        n_repeats=perm_n_repeats,
        top_n=perm_top_n,
    )

    xgb_top_n = cfg.get("training.evaluation.xgb_gain_importance.top_n", 30)
    plot_xgb_gain_importance(
        pipeline=best_model,
        feat_names=feat_names,
        out_path=os.path.join(OUTPUT_MODEL_FOLDER, "xgb_gain_importance.png"),
        top_n=xgb_top_n,
    )

    top_k_pdp = cfg.get("training.evaluation.pdp.top_k_features", 10)
    top_feats_for_pdp = imp_df.head(top_k_pdp)["feature"].tolist()

    majority_class_index = int(pd.Series(y_train).value_counts().idxmax())
    majority_class_name = le.inverse_transform([majority_class_index])[0]
    print(f"PDP target class -> index={majority_class_index} name={majority_class_name}")

    plot_pdp_for_top_features(
        pipeline=best_model,
        X=X_test,
        feat_names=feat_names,  # names after pruning
        out_dir=os.path.join(OUTPUT_MODEL_FOLDER, "pdp"),
        top_features=top_feats_for_pdp,  # list of names
        target=majority_class_index,  # required in multiclass
    )

