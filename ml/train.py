"""Train and evaluate Decision Tree, Random Forest and MLP on simulated flows.

* Class imbalance: DT/RF use class_weight; sklearn's MLP has no class_weight, so its training
  set is oversampled (minority rows duplicated) - the test set is never touched.
* ALL metrics come from predictions on a held-out stratified test split.
"""
import time
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier
from sklearn.utils import resample

import config
from ml.features import make_features
from simulation.network import build_devices
from simulation.traffic import generate_dataset

MODEL_NAMES = ["decision_tree", "random_forest", "mlp"]


def build_model(name, seed=42):
    if name == "decision_tree":
        return DecisionTreeClassifier(max_depth=8, class_weight="balanced", random_state=seed)
    if name == "random_forest":
        return RandomForestClassifier(n_estimators=100, max_depth=12, class_weight="balanced_subsample",
                                      random_state=seed, n_jobs=1)
    if name == "mlp":
        return make_pipeline(StandardScaler(), MLPClassifier(hidden_layer_sizes=(32, 16), max_iter=400,
                                                             random_state=seed))
    raise ValueError(name)


def _oversample(X, y, seed):
    top = pd.Series(y).value_counts().max()
    parts = [resample(X[y == c], y[y == c], replace=True, n_samples=top, random_state=seed) for c in np.unique(y)]
    return pd.concat([p[0] for p in parts]), np.concatenate([p[1] for p in parts])


def train_and_evaluate(df, seed=42, test_size=0.25):
    X, y = make_features(df), df["label"].to_numpy(dtype=object)
    X_tr, X_te, y_tr, y_te, _, idx_te = train_test_split(X, y, np.arange(len(df)), test_size=test_size,
                                                          stratify=y, random_state=seed)
    models, rows, confs = {}, [], {}
    for name in MODEL_NAMES:
        m = build_model(name, seed)
        Xf, yf = _oversample(X_tr, y_tr, seed) if name == "mlp" else (X_tr, y_tr)
        t0 = time.perf_counter()
        m.fit(Xf, yf)
        train_t = time.perf_counter() - t0
        pred = m.predict(X_te)
        p, r, f, _ = precision_recall_fscore_support(y_te, pred, average="macro", zero_division=0)
        yb, pb = (y_te != "normal"), (pred != "normal")        # binary view: attack vs normal
        bp, br, bf, _ = precision_recall_fscore_support(yb, pb, average="binary", zero_division=0)
        rows.append(dict(model=name, accuracy=accuracy_score(y_te, pred), precision_macro=p, recall_macro=r,
                         f1_macro=f, attack_precision=bp, attack_recall=br, attack_f1=bf,
                         train_time_s=train_t))
        confs[name] = confusion_matrix(y_te, pred, labels=config.LABELS)
        models[name] = m
    return dict(models=models, metrics=pd.DataFrame(rows), confusion=confs, classes=list(config.LABELS),
                test_flows=df.iloc[idx_te].reset_index(drop=True), seed=seed, n_train=len(X_tr), n_test=len(X_te),
                class_counts=df["label"].value_counts().to_dict())


def save_bundle(bundle, models_dir=config.MODELS_DIR):
    models_dir.mkdir(parents=True, exist_ok=True)
    for name, m in bundle["models"].items():
        joblib.dump(m, models_dir / f"{name}.joblib")
    joblib.dump(bundle, models_dir / "bundle.joblib")
    bundle["metrics"].to_csv(models_dir / "metrics.csv", index=False)


def load_or_train(models_dir=config.MODELS_DIR, n=6000, seed=config.SEED, force=False):
    path = models_dir / "bundle.joblib"
    if path.exists() and not force:
        try:
            return joblib.load(path)
        except Exception:        # e.g. sklearn version changed - just retrain
            pass
    df = generate_dataset(build_devices(), n=n, seed=seed)
    bundle = train_and_evaluate(df, seed=seed)
    save_bundle(bundle, models_dir)
    return bundle


def predict(bundle, name, flows):
    """Return flows' predicted label, attack probability and per-class probabilities."""
    model = bundle["models"][name]
    proba = model.predict_proba(make_features(flows))
    classes = list(model.classes_)
    out = pd.DataFrame(proba, columns=[f"p_{c}" for c in classes], index=flows.index)
    out["attack_prob"] = 1.0 - out["p_normal"]
    attack_cols = [f"p_{c}" for c in classes if c != "normal"]
    best_attack = out[attack_cols].idxmax(axis=1).str[2:]
    out["predicted_label"] = np.where(out["attack_prob"] >= config.ATTACK_THRESHOLD, best_attack, "normal")
    return out
