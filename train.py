"""Train, tune, calibrate, evaluate and save the heart-disease model.

    python train.py                  # downloads the 4 UCI sites (~900 patients)
    python train.py --csv data.csv   # or use a local CSV (UCI column coding)
"""
import argparse
import json
import os
import warnings

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import (GradientBoostingClassifier, RandomForestClassifier,
                              VotingClassifier)
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (ConfusionMatrixDisplay, RocCurveDisplay, brier_score_loss,
                             classification_report, precision_score, recall_score,
                             roc_auc_score)
from sklearn.model_selection import (GridSearchCV, RepeatedStratifiedKFold, StratifiedKFold,
                                     cross_val_predict, cross_val_score, train_test_split)
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC

from common import (COLUMNS, FEATURES, METRICS_PATH, MODEL_PATH, NUMERIC, OUT_DIR,
                    build_preprocessor)

warnings.filterwarnings("ignore")
SEED = 42
BASE = "https://archive.ics.uci.edu/ml/machine-learning-databases/heart-disease/processed."
SITES = ["cleveland", "hungarian", "switzerland", "va"]
TARGET_RECALL = 0.90   # clinical goal: catch >= 90% of true patients


# ------------------------------------------------------------- acquire + clean
def load_data(csv=None):
    if csv:
        df = pd.read_csv(csv)
        df.columns = [c.strip().lower() for c in df.columns]
        df = df.rename(columns={"num": "target", "thalch": "thalach"})
        if "dataset" not in df:
            df["dataset"] = "local"
        return df
    frames = []
    for s in SITES:
        f = pd.read_csv(f"{BASE}{s}.data", header=None, names=COLUMNS, na_values="?")
        f["dataset"] = s
        frames.append(f)
    return pd.concat(frames, ignore_index=True)


def clean_data(df):
    df = df[[c for c in FEATURES + ["target", "dataset"] if c in df.columns]].copy()
    for c in FEATURES + ["target"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df = df.dropna(subset=["target"])
    df["target"] = (df["target"] > 0).astype(int)
    # zeros that are really "not recorded"
    df.loc[df["chol"] <= 0, "chol"] = np.nan
    df.loc[df["trestbps"] <= 0, "trestbps"] = np.nan
    df.loc[~df["thalach"].between(40, 250), "thalach"] = np.nan
    n = len(df)
    df = df.drop_duplicates().reset_index(drop=True)   # duplicates inflate accuracy!
    print(f"[clean] {n} rows -> {len(df)} after removing {n - len(df)} duplicates")
    for col in NUMERIC:                                  # winsorise extreme outliers
        q1, q3 = df[col].quantile([.25, .75])
        df[col] = df[col].clip(q1 - 3 * (q3 - q1), q3 + 3 * (q3 - q1))
    print("[clean] target balance:", df["target"].value_counts(normalize=True).round(2).to_dict())
    return df


# ------------------------------------------------------------------- modelling
def candidates():
    return {
        "logreg": (LogisticRegression(max_iter=3000, class_weight="balanced"),
                   {"clf__C": [0.03, 0.1, 0.3, 1, 3]}),
        "svm": (SVC(probability=True, class_weight="balanced", random_state=SEED),
                {"clf__C": [0.3, 1, 3], "clf__kernel": ["rbf", "linear"]}),
        "random_forest": (RandomForestClassifier(class_weight="balanced_subsample", random_state=SEED),
                          {"clf__n_estimators": [300], "clf__max_depth": [4, 6, None],
                           "clf__min_samples_leaf": [1, 3]}),
        "grad_boost": (GradientBoostingClassifier(random_state=SEED),
                       {"clf__n_estimators": [100, 200], "clf__learning_rate": [0.03, 0.1],
                        "clf__max_depth": [2, 3]}),
    }


def select_model(X, y):
    inner = StratifiedKFold(5, shuffle=True, random_state=SEED)
    outer = RepeatedStratifiedKFold(n_splits=5, n_repeats=2, random_state=SEED + 1)
    tuned = {}
    for name, (clf, grid) in candidates().items():
        pipe = Pipeline([("prep", build_preprocessor()), ("clf", clf)])
        gs = GridSearchCV(pipe, grid, cv=inner, scoring="roc_auc", n_jobs=-1).fit(X, y)
        tuned[name] = gs.best_estimator_
    tuned["ensemble"] = VotingClassifier([(k, clone(v)) for k, v in tuned.items()],
                                         voting="soft")
    scores = {}
    for name, est in tuned.items():
        s = cross_val_score(est, X, y, cv=outer, scoring="roc_auc", n_jobs=-1)
        scores[name] = (s.mean(), s.std())
        print(f"[model] {name:14s} CV AUC = {s.mean():.3f} +/- {s.std():.3f}")
    best = max(scores, key=lambda k: scores[k][0])
    print(f"[model] selected: {best}")
    return best, tuned[best], {k: round(v[0], 4) for k, v in scores.items()}


def pick_threshold(y, p, target_recall=TARGET_RECALL):
    """Highest threshold that still reaches the recall target (=> best precision)."""
    ok = [t for t in np.linspace(0.05, 0.95, 91) if recall_score(y, p >= t) >= target_recall]
    return float(max(ok)) if ok else 0.5


def bootstrap_ci(y, p, thr, n=1000):
    rng = np.random.default_rng(SEED)
    y = np.asarray(y)
    aucs, recs = [], []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        if len(np.unique(y[i])) < 2:
            continue
        aucs.append(roc_auc_score(y[i], p[i]))
        recs.append(recall_score(y[i], p[i] >= thr))
    f = lambda a: [round(float(np.percentile(a, q)), 3) for q in (2.5, 97.5)]
    return {"auc_95ci": f(aucs), "recall_95ci": f(recs)}


def leave_one_site_out(df, estimator):
    """External validation: train on 3 hospitals, test on the 4th."""
    out = {}
    if "dataset" not in df or df["dataset"].nunique() < 2:
        return out
    for site in sorted(df["dataset"].unique()):
        te, tr = df[df.dataset == site], df[df.dataset != site]
        if te["target"].nunique() < 2 or len(te) < 30:
            continue
        m = clone(estimator).fit(tr[FEATURES], tr["target"])
        out[site] = round(roc_auc_score(te["target"], m.predict_proba(te[FEATURES])[:, 1]), 3)
    return out


# ------------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv")
    args = ap.parse_args()
    os.makedirs(OUT_DIR, exist_ok=True)

    df = clean_data(load_data(args.csv))
    X, y = df[FEATURES], df["target"]
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, stratify=y, random_state=SEED)

    name, best, cv_scores = select_model(X_tr, y_tr)
    site_auc = leave_one_site_out(df, best)
    print("[external] leave-one-site-out AUC:", site_auc)

    # probability calibration + recall-targeted threshold (chosen on train folds only)
    model = CalibratedClassifierCV(clone(best), method="sigmoid", cv=5)
    oof = cross_val_predict(model, X_tr, y_tr, cv=StratifiedKFold(5, shuffle=True, random_state=SEED),
                            method="predict_proba")[:, 1]
    thr = pick_threshold(y_tr, oof)
    model.fit(X_tr, y_tr)

    p = model.predict_proba(X_te)[:, 1]
    pred = (p >= thr).astype(int)
    print(f"\n[test] threshold={thr:.2f}  AUC={roc_auc_score(y_te, p):.3f}  Brier={brier_score_loss(y_te, p):.3f}")
    print(classification_report(y_te, pred, target_names=["No disease", "Disease"]))

    fig, ax = plt.subplots(1, 2, figsize=(11, 4.5))
    ConfusionMatrixDisplay.from_predictions(y_te, pred, ax=ax[0], cmap="Blues")
    RocCurveDisplay.from_predictions(y_te, p, ax=ax[1])
    ax[0].set_title(f"Confusion matrix ({name})"); ax[1].set_title("ROC curve")
    plt.tight_layout(); plt.savefig(f"{OUT_DIR}/evaluation.png", dpi=130); plt.close()

    pi = permutation_importance(model, X_te, y_te, scoring="roc_auc", n_repeats=20, random_state=SEED)
    imp = pd.Series(pi.importances_mean, index=FEATURES).sort_values()
    imp.plot.barh(figsize=(7, 5), title="Permutation importance (drop in test AUC)")
    plt.tight_layout(); plt.savefig(f"{OUT_DIR}/feature_importance.png", dpi=130); plt.close()

    metrics = {
        "model": name, "n_patients": int(len(df)), "n_test": int(len(y_te)),
        "cv_auc": cv_scores, "leave_one_site_out_auc": site_auc,
        "test_auc": round(roc_auc_score(y_te, p), 3),
        "test_accuracy": round(float((pred == y_te).mean()), 3),
        "test_recall": round(recall_score(y_te, pred), 3),
        "test_precision": round(precision_score(y_te, pred), 3),
        "brier": round(brier_score_loss(y_te, p), 3), "threshold": round(thr, 2),
        **bootstrap_ci(y_te, p, thr),
        "top_features": imp.tail(5)[::-1].round(4).to_dict(),
    }
    json.dump(metrics, open(METRICS_PATH, "w"), indent=2)
    joblib.dump({"model": model, "threshold": thr}, MODEL_PATH)
    print("[save]", MODEL_PATH, "and", METRICS_PATH)
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
