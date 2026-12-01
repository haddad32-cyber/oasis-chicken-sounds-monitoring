"""Score whole ChickenSense recordings with a sliding window to count real false alerts.

For each held-out recording group, a model is trained on the clip features of
all other groups (from cut_chickensense.py), then slid across every 30 s file
of the held-out group. A flagged window that touches a labeled peck is a hit.
Flagged windows that touch no peck merge into runs, and each run is one false
alert.
This assumes the labeled files mark every peck.

With --model logistic, the alert threshold for each held-out group is tuned on
the other groups' recordings only: each of them is scored by a model that never
saw it, and the threshold is chosen from those scores.
"""
import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from cut_chickensense import events, source_name
from evaluate import fit, fit_logistic, load, predict, probability, select_features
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


def outcome(recording, positive, window):
    """Alerting windows, false alerts, pecks touched and seconds flagged for one file.

    A flagged window that touches a labeled peck is a hit. Flagged windows that
    touch no peck merge into runs, and each run counts as one false alert, so
    flagging the gaps between pecks is penalised however long they are.
    """
    truth = recording["window_truth"]
    false_runs = alerts(positive & ~truth, recording["starts"], window)
    hits = [a for a in alerts(positive, recording["starts"], window)]
    touched = sum(any(overlaps(a, t) for a in hits) for t in recording["pecks"])
    flagged = sum(e - s for s, e in hits)
    return np.count_nonzero(positive), len(false_runs), touched, flagged, np.count_nonzero(positive & truth)


def choose_threshold(scored, window, max_false_per_hour):
    """Pick a threshold from (recording, scores) pairs the model never trained on."""
    scores = np.concatenate([s for _, s in scored])
    truth = np.concatenate([r["window_truth"] for r, _ in scored])
    hours = sum(r["seconds"] for r, _ in scored) / 3600
    candidates = np.unique(np.quantile(scores, np.linspace(0.01, 0.995, 120)))
    balanced = np.array([(np.mean(scores[truth] >= t) + np.mean(scores[~truth] < t)) / 2 for t in candidates])
    if max_false_per_hour is not None:  # only thresholds that keep false alerts under the cap
        false = np.array([sum(outcome(r, s >= t, window)[1] for r, s in scored) for t in candidates])
        if (false / hours <= max_false_per_hour).any():
            balanced[false / hours > max_false_per_hour] = -1
        else:
            return float(candidates[-1])
    return float(candidates[int(np.argmax(balanced))])  # best balanced recall of windows


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("labeled", type=Path, help="Folder with audio/ and labels.json")
    parser.add_argument("clips_csv", help="Training clip features from cut_chickensense.py")
    parser.add_argument("--features", help="Comma-separated feature columns, or 'basic'")
    parser.add_argument("--model", choices=("centroid", "logistic"), default="centroid")
    parser.add_argument("--max-false-per-hour", type=float,
                        help="Logistic only: tune the threshold to stay under this many false alerts per hour "
                             "(default: best balanced recall of windows)")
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

    # Window features for every file, computed once.
    recordings = defaultdict(list)
    for name in sorted(tasks):
        samples, rate = read(args.labeled / "audio" / name)
        length, hop = round(window * rate), round(args.hop * rate)
        firsts = range(0, len(samples) - length + 1, hop)
        starts = [f / rate for f in firsts]
        pecks = [(s, e) for s, e, label in events(tasks[name]) if label == "Pecking"]
        recordings[group_of_source[name]].append(dict(
            starts=starts, pecks=pecks, seconds=len(samples) / rate,
            windows=np.array([[features(samples[f:f + length], rate)[k] for k in names] for f in firsts]),
            window_truth=np.array([any(overlaps((s, s + window), p) for p in pecks) for s in starts])))

    totals = np.zeros(5)
    seconds = pecks = 0.0
    per_group, thresholds = [], []
    for group, held_out in sorted(recordings.items()):
        train = groups != group
        if args.model == "centroid":
            model = fit(x[train], y[train], classes)
            decide = lambda w: predict(model, w, classes) == args.alert
        else:
            scored = []
            for inner, inner_recordings in recordings.items():
                if inner == group:
                    continue
                keep = train & (groups != inner)
                inner_model = fit_logistic(x[keep], y[keep] == args.alert)
                scored += [(r, probability(inner_model, r["windows"])) for r in inner_recordings]
            threshold = choose_threshold(scored, window, args.max_false_per_hour)
            thresholds.append(threshold)
            model = fit_logistic(x[train], y[train] == args.alert)
            decide = lambda w: probability(model, w) >= threshold
        group_false = group_seconds = 0.0
        for recording in held_out:
            result = outcome(recording, decide(recording["windows"]), window)
            totals += result
            group_false += result[1]
            group_seconds += recording["seconds"]
            pecks += len(recording["pecks"])
        seconds += group_seconds
        per_group.append(group_false / group_seconds * 3600)

    flagged_windows, false_alerts, touched, flagged, hit_windows = totals
    hours = seconds / 3600
    print(f"Model: {args.model}" + (f", thresholds {min(thresholds):.2f}-{max(thresholds):.2f} tuned on other recordings"
                                    if thresholds else ""))
    print(f"Features: {', '.join(names)}")
    print(f"Audio scored: {seconds / 60:.1f} min in {len(recordings)} held-out groups, "
          f"{window:.2f} s windows every {args.hop:.2f} s")
    print(f"False alerts: {false_alerts:.0f} ({false_alerts / hours:.0f} per hour; per-group median "
          f"{np.median(per_group):.0f}, range {min(per_group):.0f}-{max(per_group):.0f})")
    print(f"Flagged windows that touch a peck: {hit_windows / max(flagged_windows, 1):.3f}")
    print(f"Labeled pecks touched by an alert: {touched:.0f}/{pecks:.0f} = {touched / max(pecks, 1):.3f}")
    print(f"Share of audio flagged: {flagged / seconds:.3f}")


if __name__ == "__main__":
    main()
