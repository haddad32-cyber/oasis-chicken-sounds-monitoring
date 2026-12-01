"""Evaluate a nearest-centroid classifier, holding out each recording group.

Reports the study protocol metrics: class counts, confusion matrix,
per-class recall and false alerts per monitored hour.
"""
import argparse
import csv
import sys

import numpy as np

REQUIRED = ("sha256", "group", "label")
# Classifier features written by monitor.py in this repository.
FEATURES = ("rms", "crossings_per_second", "clipped_fraction")
# Acquisition settings that must match across clips, or the features of
# different clips are not comparable.
SETTINGS = ("sample_rate",)


class InputError(Exception):
    """Raised for problems in the supplied CSV files."""


def load_rows(filenames):
    """Read labeled rows from feature CSVs written by the same monitor."""
    rows = []
    seen = {}
    header = header_file = None
    for filename in filenames:
        with open(filename, newline="", encoding="utf-8-sig") as stream:
            reader = csv.DictReader(stream)
            columns = reader.fieldnames or []
            missing = [c for c in REQUIRED if c not in columns]
            if missing:
                raise InputError(
                    f"{filename} is missing column(s) {', '.join(missing)}; "
                    "use CSV files written by monitor.py")
            missing = [c for c in FEATURES if c not in columns]
            if missing:
                raise InputError(
                    f"{filename} is not a chicken sound feature CSV: it lacks {', '.join(missing)}. "
                    "It may come from another species' monitor.")
            if header is None:
                header, header_file = columns, filename
            elif set(columns) != set(header):
                raise InputError(
                    f"{filename} has columns {', '.join(columns)} but {header_file} has "
                    f"{', '.join(header)}. This evaluator takes chicken sound CSVs written by this repository's monitor.py only.")
            for line, row in enumerate(reader, start=2):
                if not (row["label"] or "").strip():
                    continue
                if row["sha256"] in seen:
                    raise InputError(
                        f"Recording {row['sha256']} appears in both {seen[row['sha256']]} and "
                        f"{filename} line {line}")
                seen[row["sha256"]] = f"{filename} line {line}"
                row["_source"] = f"{filename} line {line}"
                rows.append(row)
    if not rows:
        raise InputError("Supply labeled feature CSV files")
    return rows


def _number(row, column):
    try:
        value = float(row[column])
    except (TypeError, ValueError):
        raise InputError(f"{row['_source']}: {column} is not a number: {row[column]!r}") from None
    if not np.isfinite(value):
        raise InputError(f"{row['_source']}: {column} is not finite: {row[column]!r}")
    return value


def prepare(rows):
    """Return feature names, feature matrix, labels, groups and durations."""
    features = list(FEATURES)
    for setting in SETTINGS:
        if setting in rows[0]:
            values = sorted({_number(row, setting) for row in rows})
            if len(values) > 1:
                raise InputError(
                    f"Clips were recorded at different {setting} values "
                    f"({', '.join(f'{v:g}' for v in values)}); features are not comparable. "
                    "Evaluate one acquisition setting at a time.")
    x = np.array([[_number(row, k) for k in features] for row in rows])
    y = np.array([row["label"].strip() for row in rows])
    groups = np.array([row["group"] for row in rows])
    durations = None
    if "duration_s" in rows[0]:
        durations = np.array([_number(row, "duration_s") for row in rows])
    return features, x, y, groups, durations


def cross_validate(x, y, groups):
    """Leave-one-group-out nearest centroid. Returns predicted labels."""
    classes = np.unique(y)
    if len(classes) < 2 or any(len(set(groups[y == c])) < 2 for c in classes):
        raise InputError("Each of at least two labels must occur in two independent groups")
    predicted = np.empty(len(y), dtype=object)
    for group in np.unique(groups):
        train = groups != group
        scale = x[train].std(axis=0)
        scale[scale == 0] = 1
        centers = np.array([x[train & (y == c)].mean(axis=0) for c in classes])
        for i in np.flatnonzero(~train):
            distance = np.sum(((centers - x[i]) / scale) ** 2, axis=1)
            predicted[i] = classes[np.argmin(distance)]
    return predicted.astype(str)


def metrics(observed, predicted, durations=None):
    """Class counts, confusion matrix, per-class recall, false alerts per hour.

    A false alert for class c is a clip predicted as c whose observed label
    is different. The rate divides by the total duration of all evaluated
    clips, which is the monitored time.
    """
    classes = sorted(set(observed) | set(predicted))
    index = {c: i for i, c in enumerate(classes)}
    confusion = np.zeros((len(classes), len(classes)), dtype=int)
    for o, p in zip(observed, predicted):
        confusion[index[o], index[p]] += 1
    counts = confusion.sum(axis=1)
    recall = {c: (confusion[i, i] / counts[i] if counts[i] else None) for c, i in index.items()}
    false_alerts = {c: int(confusion[:, i].sum() - confusion[i, i]) for c, i in index.items()}
    hours = None
    per_hour = None
    if durations is not None:
        hours = float(np.sum(durations)) / 3600
        if hours > 0:
            per_hour = {c: n / hours for c, n in false_alerts.items()}
    return {
        "classes": classes,
        "counts": {c: int(counts[i]) for c, i in index.items()},
        "confusion": confusion,
        "recall": recall,
        "false_alerts": false_alerts,
        "monitored_hours": hours,
        "false_alerts_per_hour": per_hour,
    }


def format_report(result, n_groups):
    classes = result["classes"]
    lines = [f"Clips: {sum(result['counts'].values())} in {n_groups} held-out groups", ""]
    lines.append("Class counts (observed)")
    for c in classes:
        lines.append(f"  {c}: {result['counts'][c]}")
    lines.append("")
    lines.append("Confusion matrix (rows observed, columns predicted)")
    width = max(len(c) for c in classes + ["observed"])
    cell = max(max(len(c) for c in classes), 5)
    lines.append("  " + "observed".ljust(width) + "  " + "  ".join(c.rjust(cell) for c in classes))
    for i, c in enumerate(classes):
        cells = "  ".join(str(v).rjust(cell) for v in result["confusion"][i])
        lines.append("  " + c.ljust(width) + "  " + cells)
    lines.append("")
    lines.append("Per-class recall")
    for c in classes:
        r = result["recall"][c]
        total = result["counts"][c]
        hit = result["confusion"][classes.index(c), classes.index(c)]
        lines.append(f"  {c}: " + ("n/a" if r is None else f"{r:.3f} ({hit}/{total})"))
    lines.append("")
    if result["false_alerts_per_hour"] is None:
        lines.append("False alerts per monitored hour: n/a (CSV has no duration_s column; "
                     "re-run monitor.py to add it)")
        for c in classes:
            lines.append(f"  {c}: {result['false_alerts'][c]} false alerts")
    else:
        lines.append(f"False alerts per monitored hour ({result['monitored_hours']:.3f} h monitored)")
        for c in classes:
            lines.append(f"  {c}: {result['false_alerts_per_hour'][c]:.2f} "
                         f"({result['false_alerts'][c]} false alerts)")
    return "\n".join(lines) + "\n"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("csv", nargs="+", help="Feature CSV files written by monitor.py")
    parser.add_argument("--predictions", metavar="FILE",
                        help="Also write per-clip held-out predictions to this CSV file")
    args = parser.parse_args(argv)
    try:
        rows = load_rows(args.csv)
        _, x, y, groups, durations = prepare(rows)
        predicted = cross_validate(x, y, groups)
    except (InputError, OSError) as error:
        raise SystemExit(f"error: {error}") from None
    if args.predictions:
        with open(args.predictions, "w", newline="", encoding="utf-8") as stream:
            out = csv.writer(stream, lineterminator="\n")
            out.writerow(["held_out_group", "sha256", "observed", "predicted"])
            for row, observed, guess in zip(rows, y, predicted):
                out.writerow([row["group"], row["sha256"], observed, guess])
    sys.stdout.write(format_report(metrics(list(y), list(predicted), durations),
                                   len(np.unique(groups))))


if __name__ == "__main__":
    main()
