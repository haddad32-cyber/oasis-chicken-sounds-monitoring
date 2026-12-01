"""Evaluate a peck classifier, holding out each recording group.

Two models: the original nearest-centroid ("centroid") and an L2-regularised
logistic regression ("logistic") whose alert threshold is tuned only on
recordings other than the held-out one (nested leave-one-group-out).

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


def fit_logistic(x, positive, strength=1.0, rounds=50):
    """Logistic regression on standardised features, fitted by Newton's method."""
    mean, scale = x.mean(axis=0), x.std(axis=0)
    scale[scale == 0] = 1
    z = np.column_stack([np.ones(len(x)), (x - mean) / scale])
    target = positive.astype(float)
    weights = np.zeros(z.shape[1])
    penalty = np.full(z.shape[1], strength)
    penalty[0] = 0
    for _ in range(rounds):
        p = 1 / (1 + np.exp(-np.clip(z @ weights, -30, 30)))
        gradient = z.T @ (p - target) + penalty * weights
        hessian = (z.T * (p * (1 - p))) @ z + np.diag(penalty + 1e-9)
        step = np.linalg.solve(hessian, gradient)
        weights -= step
        if np.abs(step).max() < 1e-8:
            break
    return mean, scale, weights


def probability(model, x):
    mean, scale, weights = model
    return 1 / (1 + np.exp(-np.clip(weights[0] + ((x - mean) / scale) @ weights[1:], -30, 30)))


def best_threshold(scores, positive):
    """Threshold that maximises balanced recall of positive vs the rest."""
    candidates = np.unique(np.quantile(scores, np.linspace(0.01, 0.99, 99)))
    balanced = [(np.mean(scores[positive] >= t) + np.mean(scores[~positive] < t)) / 2 for t in candidates]
    return float(candidates[int(np.argmax(balanced))])


def tuned_logistic(x, positive, groups):
    """Fit on all rows; pick the threshold from out-of-group predictions."""
    scores = np.empty(len(x))
    for group in np.unique(groups):
        inner = groups != group
        scores[~inner] = probability(fit_logistic(x[inner], positive[inner]), x[~inner])
    return fit_logistic(x, positive), best_threshold(scores, positive)


def leave_one_group_out(x, y, groups, classes, model="centroid", alert=None):
    predicted = np.empty(len(y), dtype=object)
    thresholds = []
    other = [c for c in classes if c != alert]
    for group in np.unique(groups):
        train = groups != group
        if model == "centroid":
            predicted[~train] = predict(fit(x[train], y[train], classes), x[~train], classes)
        else:
            fitted, threshold = tuned_logistic(x[train], y[train] == alert, groups[train])
            thresholds.append(threshold)
            predicted[~train] = np.where(probability(fitted, x[~train]) >= threshold, alert, other[0])
    return predicted, thresholds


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
    parser.add_argument("--model", choices=("centroid", "logistic"), default="centroid")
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

    if args.model == "logistic" and len(classes) != 2:
        raise SystemExit("The logistic model needs exactly two labels")
    predicted, thresholds = leave_one_group_out(x, y, groups, classes, args.model, alert)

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
    print(f"Model: {args.model}" + (f", alert threshold {min(thresholds):.2f}-{max(thresholds):.2f} "
          "(tuned without the held-out group)" if thresholds else ""), file=report)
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
