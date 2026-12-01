"""Evaluate a nearest-centroid classifier, holding out each recording group.

Prints the held-out predictions (optionally to a file) and a summary with class
counts, the confusion matrix, per-class recall and false alerts per monitored hour.
"""
import argparse
import csv
import sys
import numpy as np

# Columns that describe a clip rather than measure it; never used as features.
METADATA = ("sha256", "group", "label", "duration_seconds", "source", "start_seconds")


def load(filenames):
    rows, seen = [], set()
    for filename in filenames:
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
    return rows


def fit(x, y, classes):
    """Nearest-centroid model: class means and per-feature scale."""
    scale = x.std(axis=0)
    scale[scale == 0] = 1
    return np.array([x[y == c].mean(axis=0) for c in classes]), scale


def predict(model, x, classes):
    centers, scale = model
    distance = np.sum(((x[:, None, :] - centers[None]) / scale) ** 2, axis=2)
    return classes[np.argmin(distance, axis=1)]


def leave_one_group_out(x, y, groups, classes):
    predicted = np.empty(len(y), dtype=object)
    for group in np.unique(groups):
        train = groups != group
        predicted[~train] = predict(fit(x[train], y[train], classes), x[~train], classes)
    return predicted


def select_features(rows, wanted):
    available = [k for k in rows[0] if k not in METADATA]
    if not wanted:
        return available
    if wanted == "basic":
        wanted = "rms,crossings_per_second,clipped_fraction"
    names = wanted.split(",")
    missing = [n for n in names if n not in available]
    if missing:
        raise SystemExit(f"Unknown features {missing}; available: {available}")
    return names


def alert_stats(y, predicted, seconds, alert):
    """Recall of the alert class and false alerts per monitored hour."""
    positive = y == alert
    recall = np.mean(predicted[positive] == alert) if positive.any() else np.nan
    false_alerts = np.count_nonzero((predicted == alert) & ~positive)
    hours = seconds.sum() / 3600
    return recall, false_alerts, hours


def group_bootstrap(y, predicted, seconds, groups, alert, rounds, seed=0):
    """95% intervals from resampling whole recording groups with replacement."""
    rng = np.random.default_rng(seed)
    names = np.unique(groups)
    members = [np.flatnonzero(groups == g) for g in names]
    recalls, rates = [], []
    for _ in range(rounds):
        pick = np.concatenate([members[k] for k in rng.integers(len(names), size=len(names))])
        recall, false_alerts, hours = alert_stats(y[pick], predicted[pick], seconds[pick], alert)
        if not np.isnan(recall):
            recalls.append(recall)
        if hours > 0:
            rates.append(false_alerts / hours)
    interval = lambda v: np.percentile(v, [2.5, 97.5]) if v else (np.nan, np.nan)
    return interval(recalls), interval(rates)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("csv", nargs="+", help="Feature CSV files from monitor.py or cut_chickensense.py")
    parser.add_argument("--alert", help="Label that raises an alert (default: first label alphabetically)")
    parser.add_argument("--predictions", help="Write per-clip predictions here instead of stdout")
    parser.add_argument("--features", help="Comma-separated feature columns, or 'basic' for the original three")
    parser.add_argument("--bootstrap", type=int, default=1000, help="Group bootstrap rounds (0 to skip)")
    args = parser.parse_args()

    rows = load(args.csv)
    features = select_features(rows, args.features)
    x = np.array([[float(row[k]) for k in features] for row in rows])
    y = np.array([row["label"] for row in rows])
    groups = np.array([row["group"] for row in rows])
    classes = np.unique(y)
    if len(classes) < 2 or any(len(set(groups[y == c])) < 2 for c in classes):
        raise SystemExit("Each of at least two labels must occur in two independent groups")
    alert = args.alert or classes[0]
    if alert not in classes:
        raise SystemExit(f"Alert label {alert!r} not among labels {list(classes)}")
    if all(row.get("duration_seconds") for row in rows):
        seconds = np.array([float(row["duration_seconds"]) for row in rows])
    else:
        seconds = None

    predicted = leave_one_group_out(x, y, groups, classes)

    stream = open(args.predictions, "w", newline="") if args.predictions else sys.stdout
    out = csv.writer(stream, lineterminator="\n")
    out.writerow(["held_out_group", "sha256", "observed", "predicted"])
    for i in range(len(rows)):
        out.writerow([groups[i], rows[i]["sha256"], y[i], predicted[i]])
    if args.predictions:
        stream.close()
    report = sys.stdout if args.predictions else sys.stderr

    width = max(len(c) for c in classes) + 2
    print(f"\nFeatures: {', '.join(features)}", file=report)
    print(f"Clips: {len(y)} in {len(np.unique(groups))} groups, held out one group at a time", file=report)
    print("\nClass counts (clips / groups):", file=report)
    for c in classes:
        print(f"  {c:<{width}}{np.count_nonzero(y == c):>6} / {len(set(groups[y == c]))}", file=report)
    print("\nConfusion matrix (rows observed, columns predicted):", file=report)
    print(" " * (width + 2) + "".join(f"{c:>{width}}" for c in classes), file=report)
    for c in classes:
        counts = [np.count_nonzero((y == c) & (predicted == p)) for p in classes]
        print(f"  {c:<{width}}" + "".join(f"{n:>{width}}" for n in counts), file=report)
    print("\nPer-class recall:", file=report)
    for c in classes:
        print(f"  {c:<{width}}{np.mean(predicted[y == c] == c):.3f}", file=report)
    print(f"  {'balanced':<{width}}{np.mean([np.mean(predicted[y == c] == c) for c in classes]):.3f}", file=report)

    if seconds is None:
        print("\nFalse alerts per hour: needs a duration_seconds column", file=report)
        return
    recall, false_alerts, hours = alert_stats(y, predicted, seconds, alert)
    rate = false_alerts / hours
    print(f"\nAlert label: {alert}", file=report)
    print(f"  Monitored time: {hours * 60:.1f} min across all held-out clips", file=report)
    print(f"  False alerts: {false_alerts} ({rate:.0f} per monitored hour)", file=report)
    if args.bootstrap:
        (r_lo, r_hi), (f_lo, f_hi) = group_bootstrap(y, predicted, seconds, groups, alert, args.bootstrap)
        print(f"  {alert} recall {recall:.3f}, 95% group-bootstrap interval {r_lo:.3f}-{r_hi:.3f}", file=report)
        print(f"  False alerts per hour 95% group-bootstrap interval {f_lo:.0f}-{f_hi:.0f}", file=report)


if __name__ == "__main__":
    main()
