"""Three systems (audio, video, fusion), always tested on dogs they never saw."""
import warnings

import numpy as np
from sklearn.base import clone
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (balanced_accuracy_score, classification_report, confusion_matrix, f1_score)
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

# scikit-learn 1.10+ warns that C will be renamed; requirements.txt keeps us below the version that removes it.
warnings.filterwarnings("ignore", message="'C' was deprecated", category=FutureWarning)


def _model(C, seed):
    return make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=3000, class_weight="balanced",
                                                              random_state=seed))


def fit(X, y, dogs, cfg):
    """Pick C using only the training dogs, then fit on all of them."""
    folds = min(4, len(np.unique(dogs)))
    best = cfg["C_grid"][0]
    if folds >= 2 and len(cfg["C_grid"]) > 1:
        scores = {}
        for C in cfg["C_grid"]:
            got = []
            for tr, va in GroupKFold(folds).split(X, y, dogs):
                if len(np.unique(y[tr])) > 1:
                    pred = clone(_model(C, cfg["seed"])).fit(X[tr], y[tr]).predict(X[va])
                    got.append(f1_score(y[va], pred, average="macro", zero_division=0))
            scores[C] = np.mean(got) if got else 0
        best = max(scores, key=scores.get)
    return _model(best, cfg["seed"]).fit(X, y)


def proba(model, X, labels):
    """Probabilities in the order of labels. A label missing from training gets 0."""
    out = np.zeros((len(X), len(labels)))
    out[:, [labels.index(c) for c in model.classes_]] = model.predict_proba(X)
    return out


def fit_all(A, V, y, dogs, cfg):
    return {"audio": fit(A, y, dogs, cfg), "video": fit(V, y, dogs, cfg),
            "fusion_early": fit(np.hstack([A, V]), y, dogs, cfg)}


def predict_all(m, A, V, labels):
    p = {"audio": proba(m["audio"], A, labels), "video": proba(m["video"], V, labels),
         "fusion_early": proba(m["fusion_early"], np.hstack([A, V]), labels)}
    p["fusion_late"] = (p["audio"] + p["video"]) / 2
    return p


def leave_one_dog_out(A, V, y, dogs, labels, cfg):
    systems = ["audio", "video", "fusion_early", "fusion_late", "majority"]
    out = {s: np.zeros((len(y), len(labels))) for s in systems}
    for dog in np.unique(dogs):
        te, tr = dogs == dog, dogs != dog
        got = predict_all(fit_all(A[tr], V[tr], y[tr], dogs[tr], cfg), A[te], V[te], labels)
        values, counts = np.unique(y[tr], return_counts=True)
        got["majority"] = np.zeros((te.sum(), len(labels)))
        got["majority"][:, labels.index(values[counts.argmax()])] = 1
        for s in systems:
            out[s][te] = got[s]
    return out


def macro_f1(y, P, labels):
    present = [c for c in labels if c in set(y)]
    return f1_score(y, np.array(labels)[P.argmax(1)], labels=present, average="macro", zero_division=0)


def compare(y, P, dogs, labels, cfg):
    """Fusion minus the BEST single system, with a 95% interval from resampling whole dogs.

    The best single system is chosen again inside every resample, so the comparison stays fair.
    """
    main, singles = cfg["primary_fusion"], ("audio", "video")
    rng = np.random.default_rng(cfg["seed"])
    groups = [np.flatnonzero(dogs == d) for d in np.unique(dogs)]

    def gain(idx):
        f = {s: macro_f1(y[idx], P[s][idx], labels) for s in (main, *singles)}
        return f[main] - max(f[s] for s in singles)

    draws = [gain(np.concatenate([groups[i] for i in rng.integers(0, len(groups), len(groups))]))
             for _ in range(cfg["bootstrap"])]
    lo, hi = np.percentile(draws, [2.5, 97.5])
    return {"gain": gain(np.arange(len(y))), "low": lo, "high": hi, "supported": bool(lo > 0)}


def summary(y, P, dogs, labels, cfg):
    names = np.array(labels)
    rows = {}
    for s, p in P.items():
        pred, sure = names[p.argmax(1)], p.max(1) >= cfg["abstain_below"]
        per_dog = [macro_f1(y[dogs == d], p[dogs == d], labels) for d in np.unique(dogs)]
        rows[s] = {"macro_f1": macro_f1(y, p, labels),
                   "balanced_accuracy": balanced_accuracy_score(y, pred),
                   "per_dog_f1_min": min(per_dog), "per_dog_f1_max": max(per_dog),
                   "answered": float(sure.mean()),
                   "accuracy_when_answered": float((pred[sure] == y[sure]).mean()) if sure.any() else None}
    return rows


def details(y, p, labels):
    pred = np.array(labels)[p.argmax(1)]
    return (classification_report(y, pred, labels=labels, zero_division=0),
            confusion_matrix(y, pred, labels=labels))
