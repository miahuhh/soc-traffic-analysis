# SOC Traffic Analysis

Team project (CyberShield Analysts) for Penn State CYBER 362: SOC analysis for a simulated organization. This repo holds the machine learning portion. I was the primary contributor. Code cleanup, bug fixes and leakage checks were done after the course with AI assistance.

## Flow classification (`classify.py`)
Attack vs Normal on course-provided labeled flow data (June 2010): 171,380 flows, 2.2% attack.

Attack-class F1:

| Model | Random split | No ports or appName | Unseen host pairs, no ports or appName |
|---|---|---|---|
| Random Forest | 0.996 | 0.997 | 0.985 |
| Decision Tree | 0.994 | 0.994 | 0.985 |
| SVM (RBF) | 0.991 | 0.984 | 0.984 |
| Logistic Regression | 0.967 | 0.923 | 0.979 |

Full metrics: `results/metrics.csv`. Confusion matrices are for the random split.

**Reading these numbers:** scores stay high without service identifiers and on host pairs not seen in training. All data still comes from one short capture window in one environment, so this does not show the models would detect other attack types or work on another network. Payload length and byte count features may capture traits specific to this attack traffic.

## Packet clustering (`cluster.py`)
K-Means and DBSCAN over a 1.4M packet Wireshark CSV export (a different dataset from the labeled flows).

The course version of this analysis had faults that are fixed here: TLS packets were never flagged, and the DBSCAN and row samples were not uniformly random. Results from the course version are not included, and the fixed script has not yet been rerun on the original capture. Clusters describe traffic groupings; they are not evidence of malicious activity on their own.

## Run
```sh
pip install -r requirements.txt
python classify.py LabeledFlowsMonJun14.csv
python cluster.py TrafficCapture20150728.csv
```
Datasets are not included.
