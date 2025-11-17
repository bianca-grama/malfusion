from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from config import get_config

cfg = get_config()


def build_pipeline(clf_params=None):
    if clf_params is None:
        clf_params = {
            "tree_method": "hist",
            "device": "cuda",
            "n_estimators": 100, "max_depth": 6,
            "learning_rate": 0.1, "subsample": 1.0,
            "colsample_bytree": 1.0, "verbosity": 1,
            "objective": "multi:softprob"
        }
        if cfg.get("training.use_gpu", True):
            clf_params["tree_method"] = "gpu_hist"
            clf_params["device"] = "cuda:0"

    return Pipeline([
        ("scale", StandardScaler()),
        ("clf", XGBClassifier(**clf_params)),
    ])
