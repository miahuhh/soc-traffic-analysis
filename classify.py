"""Attack vs Normal flow classification, with leakage checks.

Usage: python classify.py LabeledFlowsMonJun14.csv
Writes metrics and confusion matrices to results/.
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import ConfusionMatrixDisplay, f1_score, precision_score, recall_score
from sklearn.model_selection import StratifiedGroupKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

SEED = 42
OUT = Path("results")
# Fields that identify the service or tool rather than how the flow behaves
IDENTIFIERS = ["appName", "sourcePort", "destinationPort"]
FEATURES = IDENTIFIERS + [
    "totalSourceBytes", "totalDestinationBytes", "totalDestinationPackets",
    "totalSourcePackets", "direction", "sourceTCPFlagsDescription",
    "destinationTCPFlagsDescription", "protocolName", "duration_sec",
    "sourcePayloadAsBase64_len", "destinationPayloadAsBase64_len",
    "destinationPayloadAsUTF_len",
]


def load(path):
    df = pd.read_csv(path, low_memory=False)
    start = pd.to_datetime(df["startDateTime"])
    df["duration_sec"] = (pd.to_datetime(df["stopDateTime"]) - start).dt.total_seconds()
    for col in ["sourcePayloadAsBase64", "destinationPayloadAsBase64", "destinationPayloadAsUTF"]:
        df[col + "_len"] = df[col].fillna("").astype(str).str.len()
    return df


def models():
    return {
        "LogisticRegression": LogisticRegression(max_iter=1000, class_weight="balanced", random_state=SEED),
        "DecisionTree": DecisionTreeClassifier(class_weight="balanced", random_state=SEED),
        "RandomForest": RandomForestClassifier(n_estimators=300, class_weight="balanced_subsample",
                                               random_state=SEED, n_jobs=-1),
        "SVM": SVC(kernel="rbf", class_weight="balanced", random_state=SEED, cache_size=1000),
    }


def evaluate(df, features, train, test, experiment, plot=False):
    X, y = df[features], df["Label"]
    numeric = [c for c in features if pd.api.types.is_numeric_dtype(X[c])]
    prep = ColumnTransformer([
        ("num", Pipeline([("impute", SimpleImputer(strategy="median")),
                          ("scale", StandardScaler())]), numeric),
        ("cat", Pipeline([("impute", SimpleImputer(strategy="most_frequent")),
                          ("onehot", OneHotEncoder(handle_unknown="ignore"))]),
         [c for c in features if c not in numeric]),
    ])
    rows = []
    for name, model in models().items():
        pipe = Pipeline([("prep", prep), ("model", model)])
        pred = pipe.fit(X.iloc[train], y.iloc[train]).predict(X.iloc[test])
        truth = y.iloc[test]
        args = dict(pos_label="Attack", zero_division=0)
        rows.append({
            "experiment": experiment, "model": name,
            "attack_precision": precision_score(truth, pred, **args),
            "attack_recall": recall_score(truth, pred, **args),
            "attack_f1": f1_score(truth, pred, **args),
            "test_flows": len(test), "test_attacks": int((truth == "Attack").sum()),
        })
        print(rows[-1], flush=True)
        if plot:
            ConfusionMatrixDisplay.from_predictions(truth, pred)
            plt.title(name)
            plt.savefig(OUT / f"{name}_confusion_matrix.png", dpi=150, bbox_inches="tight")
            plt.close()
    return rows


def main():
    OUT.mkdir(exist_ok=True)
    df = load(sys.argv[1])
    index = list(range(len(df)))
    train, test = train_test_split(index, test_size=0.25, stratify=df["Label"], random_state=SEED)

    rows = evaluate(df, FEATURES, train, test, "random split", plot=True)

    behavior = [f for f in FEATURES if f not in IDENTIFIERS]
    rows += evaluate(df, behavior, train, test, "random split, no ports or appName")

    # Keep all flows between one host pair on the same side of the split
    pairs = df["source"].astype(str) + ">" + df["destination"].astype(str)
    g_train, g_test = next(StratifiedGroupKFold(n_splits=4, shuffle=True, random_state=SEED)
                           .split(df, df["Label"], pairs))
    rows += evaluate(df, behavior, g_train, g_test, "unseen host pairs, no ports or appName")

    pd.DataFrame(rows).round(4).to_csv(OUT / "metrics.csv", index=False)


if __name__ == "__main__":
    main()
