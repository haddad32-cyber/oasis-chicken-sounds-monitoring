"""Evaluate a nearest-centroid classifier, holding out each recording group."""
import csv
import sys
import numpy as np

rows = []
seen = set()
for filename in sys.argv[1:]:
    with open(filename, newline="", encoding="utf-8-sig") as stream:
        for row in csv.DictReader(stream):
            if not row["label"].strip():
                continue
            if row["sha256"] in seen:
                raise SystemExit("Duplicate recording in input")
            seen.add(row["sha256"])
            rows.append(row)
if not rows:
    raise SystemExit("Supply labeled feature CSV files")
METADATA = {"sha256", "group", "label", "utc_start", "file"}
features = [k for k in rows[0] if k not in METADATA]
x = np.array([[float(row[k]) for k in features] for row in rows])
y = np.array([row["label"] for row in rows])
groups = np.array([row["group"] for row in rows])
classes = np.unique(y)
if len(classes) < 2 or any(len(set(groups[y == c])) < 2 for c in classes):
    raise SystemExit("Each of at least two labels must occur in two independent groups")
out = csv.writer(sys.stdout, lineterminator="\n")
out.writerow(["held_out_group", "sha256", "observed", "predicted"])
for group in np.unique(groups):
    train = groups != group
    scale = x[train].std(axis=0)
    scale[scale == 0] = 1
    centers = np.array([x[train & (y == c)].mean(axis=0) for c in classes])
    for i in np.flatnonzero(~train):
        distance = np.sum(((centers - x[i]) / scale) ** 2, axis=1)
        out.writerow([group, rows[i]["sha256"], y[i], classes[np.argmin(distance)]])
