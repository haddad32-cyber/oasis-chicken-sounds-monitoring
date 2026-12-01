"""Score whole ChickenSense recordings with a sliding window to count real false alerts.

For each held-out recording group, the nearest-centroid model is trained on the
clip features of all other groups (from cut_chickensense.py), then slid across
every 30 s file of the held-out group. Consecutive windows called the alert
label merge into one alert. An alert that overlaps no labeled pecking event is
a false alert. This assumes the labeled files mark every peck.
"""
import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from cut_chickensense import events, source_name
from evaluate import fit, load, predict, select_features
from monitor import features, read


def alerts(positive, starts, window):
    """Merge runs of positive windows into (start, end) alerts."""
    runs, current = [], None
    for flag, start in zip(positive, starts):
        if flag and current and start <= current[1]:
            current[1] = start + window
        elif flag:
            current = [start, start + window]
            runs.append(current)
    return [tuple(r) for r in runs]


def overlaps(a, b):
    return a[0] < b[1] and a[1] > b[0]


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("labeled", type=Path, help="Folder with audio/ and labels.json")
    parser.add_argument("clips_csv", help="Training clip features from cut_chickensense.py")
    parser.add_argument("--features", help="Comma-separated feature columns, or 'basic'")
    parser.add_argument("--alert", default="pecking")
    parser.add_argument("--hop", type=float, default=0.05, help="Window step in seconds")
    args = parser.parse_args()

    rows = load([args.clips_csv])
    names = select_features(rows, args.features)
    x = np.array([[float(r[k]) for k in names] for r in rows])
    y = np.array([r["label"] for r in rows])
    groups = np.array([r["group"] for r in rows])
    classes = np.unique(y)
    window = float(rows[0]["duration_seconds"])
    group_of_source = {r["source"]: r["group"] for r in rows}
    tasks = {source_name(t): t for t in json.loads((args.labeled / "labels.json").read_text(encoding="utf-8"))}

    by_group = defaultdict(list)
    for name in sorted(tasks):
        by_group[group_of_source[name]].append(name)

    seconds = total_alerts = false_alerts = flagged = 0.0
    pecks = found = 0
    per_group = []
    for group, names_in_group in sorted(by_group.items()):
        train = groups != group
        model = fit(x[train], y[train], classes)
        g_false = g_seconds = 0.0
        for name in names_in_group:
            samples, rate = read(args.labeled / "audio" / name)
            length, hop = round(window * rate), round(args.hop * rate)
            firsts = range(0, len(samples) - length + 1, hop)
            windows = np.array([[features(samples[f:f + length], rate)[k] for k in names] for f in firsts])
            starts = [f / rate for f in firsts]
            found_alerts = alerts(predict(model, windows, classes) == args.alert, starts, window)
            truth = [(s, e) for s, e, label in events(tasks[name]) if label == "Pecking"]
            wrong = sum(not any(overlaps(a, t) for t in truth) for a in found_alerts)
            duration = len(samples) / rate
            seconds += duration
            g_seconds += duration
            total_alerts += len(found_alerts)
            false_alerts += wrong
            g_false += wrong
            flagged += sum(e - s for s, e in found_alerts)
            pecks += len(truth)
            found += sum(any(overlaps(a, t) for a in found_alerts) for t in truth)
        per_group.append(g_false / g_seconds * 3600)

    hours = seconds / 3600
    print(f"Features: {', '.join(names)}")
    print(f"Audio scored: {seconds / 60:.1f} min in {len(by_group)} held-out groups, "
          f"{window:.2f} s windows every {args.hop:.2f} s")
    print(f"Alerts: {total_alerts:.0f}, of which false: {false_alerts:.0f} "
          f"({false_alerts / hours:.0f} per hour; per-group median {np.median(per_group):.0f}, "
          f"range {min(per_group):.0f}-{max(per_group):.0f})")
    print(f"Alert precision: {(total_alerts - false_alerts) / max(total_alerts, 1):.3f}")
    print(f"Labeled pecks touched by an alert: {found}/{pecks} = {found / max(pecks, 1):.3f}")
    print(f"Share of audio flagged: {flagged / seconds:.3f}")


if __name__ == "__main__":
    main()
