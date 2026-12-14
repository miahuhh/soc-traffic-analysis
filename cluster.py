"""K-Means and DBSCAN over a Wireshark packet-list CSV export.

Usage: python cluster.py TrafficCapture20150728.csv
Writes plots and cluster profiles to results/clustering/.
"""
import math
import re
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import DBSCAN, KMeans
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import OneHotEncoder, StandardScaler

SEED = 42
KMEANS_ROWS, DBSCAN_ROWS, SILHOUETTE_ROWS = 100_000, 50_000, 20_000
MIN_SAMPLES = 20
OUT = Path("results/clustering")
NUMERIC = ["Length", "time_rel", "src_delta", "dst_delta", "src_private", "dst_private",
           "dns_label_len", "dns_label_entropy", "dns_dots",
           "is_dns", "is_http", "is_smb", "is_icmp", "is_tls"]


def is_private(ip):
    return int(bool(re.match(r"(10\.|192\.168\.|172\.(1[6-9]|2\d|3[01])\.)", str(ip))))


def entropy(text):
    return -sum(p * math.log2(p) for p in (text.count(c) / len(text) for c in set(text))) if text else 0.0


def features(path):
    df = pd.read_csv(path, usecols=["Time", "Source", "Destination", "Protocol", "Length", "Info"])
    # Timing gaps are computed on the full capture, before any sampling
    df = df.sort_values("Time", kind="stable").reset_index(drop=True)
    df["time_rel"] = df["Time"] - df["Time"].min()
    df["src_delta"] = df.groupby("Source")["Time"].diff().fillna(0)
    df["dst_delta"] = df.groupby("Destination")["Time"].diff().fillna(0)
    df["src_private"] = df["Source"].map(is_private)
    df["dst_private"] = df["Destination"].map(is_private)

    proto = df["Protocol"].astype(str).str.upper()
    top = proto.value_counts().head(15).index
    df["protocol"] = proto.where(proto.isin(top), "_OTHER_")
    df["is_dns"] = (proto == "DNS").astype(int)
    df["is_http"] = proto.str.startswith("HTTP").astype(int)
    df["is_smb"] = proto.str.startswith("SMB").astype(int)
    df["is_icmp"] = (proto == "ICMP").astype(int)
    df["is_tls"] = proto.str.startswith(("TLS", "SSL")).astype(int)

    # Queried name in a DNS Info line, e.g. "... query 0x1a2b A host.example.com"
    name = df["Info"].astype(str).str.extract(r"\s([A-Za-z0-9_-]+(?:\.[A-Za-z0-9_-]+)*\.[A-Za-z]{2,})")[0]
    name = name.where(df["is_dns"] == 1).fillna("")
    label = name.str.split(".").str[0]
    df["dns_label_len"] = label.str.len()
    df["dns_label_entropy"] = label.map(entropy)
    df["dns_dots"] = name.str.count(r"\.")
    return df


def report(frame, matrix, labels, name, title):
    frame = frame.assign(cluster=labels)
    profile = frame.groupby("cluster")[NUMERIC].mean().round(3)
    profile.insert(0, "count", frame["cluster"].value_counts())
    profile["top_protocols"] = frame.groupby("cluster")["protocol"].agg(
        lambda s: s.value_counts().head(3).to_dict())
    profile.sort_values("count", ascending=False).to_csv(OUT / f"{name}_profile.csv")

    points = PCA(n_components=2, random_state=SEED).fit_transform(matrix)
    plt.figure(figsize=(6, 6))
    plt.scatter(points[:, 0], points[:, 1], c=labels, s=2)
    plt.title(title)
    plt.xlabel("PCA1")
    plt.ylabel("PCA2")
    plt.savefig(OUT / f"{name}_pca.png", dpi=150, bbox_inches="tight")
    plt.close()


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    df = features(sys.argv[1])
    sample = df.sample(min(KMEANS_ROWS, len(df)), random_state=SEED).reset_index(drop=True)
    matrix = ColumnTransformer([
        ("num", StandardScaler(), NUMERIC),
        ("protocol", OneHotEncoder(), ["protocol"]),
    ], sparse_threshold=0).fit_transform(sample)

    for k in (2, 5):
        labels = KMeans(n_clusters=k, n_init=10, random_state=SEED).fit_predict(matrix)
        score = silhouette_score(matrix, labels, random_state=SEED,
                                 sample_size=min(SILHOUETTE_ROWS, len(labels)))
        print(f"K-Means k={k}: silhouette {score:.3f}, sizes {np.bincount(labels)}")
        report(sample, matrix, labels, f"kmeans_{k}", f"K-Means k={k}, silhouette {score:.3f}")

    # The sample is already in random order, so its first rows are a random subset
    n = min(DBSCAN_ROWS, len(sample))
    reduced = PCA(n_components=10, random_state=SEED).fit_transform(matrix[:n])
    distances, _ = NearestNeighbors(n_neighbors=MIN_SAMPLES).fit(reduced).kneighbors(reduced)
    eps = float(np.percentile(distances[:, -1], 95))
    labels = DBSCAN(eps=eps, min_samples=MIN_SAMPLES).fit_predict(reduced)
    clusters = len(set(labels) - {-1})
    print(f"DBSCAN eps={eps:.3f}: {clusters} clusters, {np.mean(labels == -1):.2%} noise")
    report(sample.iloc[:n], reduced, labels, "dbscan", f"DBSCAN eps={eps:.3f}, {clusters} clusters")


if __name__ == "__main__":
    main()
