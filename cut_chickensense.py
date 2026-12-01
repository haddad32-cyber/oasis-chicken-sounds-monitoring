"""Cut ChickenSense labeled events into fixed-length clips and extract features.

Each labeled event becomes one clip of --seconds centered on the event. Pecking
events are labeled "pecking"; Silence, Singing and Anomaly events become
"background" (or keep their own names with --keep-classes). Background clips
that overlap a pecking event are dropped. Every clip gets the group of the
15-minute source recording it was cut from (or its day with --group-by day), so
evaluate.py never trains and tests on the same recording.

Writes the clips as mono 16-bit WAV files and one feature CSV from monitor.py.
"""
import argparse
import csv
import hashlib
import json
import sys
import wave
from pathlib import Path

from monitor import measure


def source_name(task):
    # Label Studio prefixes uploads with an 8-character id: "8f8cafb2-2023_02_18_15_45_02_6.wav"
    upload = Path(task.get("file_upload") or task["data"]["audio"]).name
    return upload.split("-", 1)[1] if "-" in upload[:9] else upload


def group_of(name, group_by):
    # "2023_02_18_15_45_02_6.wav": 15-minute recording started 2023-02-18 15:45:02, 30 s part 6
    parts = Path(name).stem.split("_")
    return "_".join(parts[:3]) if group_by == "day" else "_".join(parts[:6])


def events(task):
    annotations = [a for a in task["annotations"] if not a.get("was_cancelled")]
    if len(annotations) != 1:
        print(f"{source_name(task)}: using first of {len(annotations)} annotations", file=sys.stderr)
    for result in annotations[0]["result"]:
        if result.get("type") == "labels":
            value = result["value"]
            for label in value["labels"]:
                yield float(value["start"]), float(value["end"]), label


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("labeled", type=Path, help="Folder with audio/ and labels.json from fetch_chickensense.py")
    parser.add_argument("clips", type=Path, help="Output folder for clip WAV files")
    parser.add_argument("--seconds", type=float, default=0.1, help="Clip length (default 0.1 s, about one peck)")
    parser.add_argument("--group-by", choices=("recording", "day"), default="recording")
    parser.add_argument("--keep-classes", action="store_true", help="Keep Silence/Singing/Anomaly separate")
    args = parser.parse_args()

    tasks = json.loads((args.labeled / "labels.json").read_text(encoding="utf-8"))
    args.clips.mkdir(parents=True, exist_ok=True)
    writer = None
    seen, duplicates = set(), 0
    for task in sorted(tasks, key=source_name):
        name = source_name(task)
        with wave.open(str(args.labeled / "audio" / name), "rb") as audio:
            if audio.getsampwidth() != 2 or audio.getnchannels() != 1:
                raise SystemExit(f"{name}: expected mono 16-bit PCM")
            rate = audio.getframerate()
            frames = audio.readframes(audio.getnframes())
        total = len(frames) // 2
        length = round(args.seconds * rate)
        found = list(events(task))
        pecks = [(s, e) for s, e, label in found if label == "Pecking"]
        for index, (start, end, label) in enumerate(sorted(found)):
            middle = (start + end) / 2
            first = min(max(round(middle * rate) - length // 2, 0), total - length)
            clip_start, clip_end = first / rate, (first + length) / rate
            if label == "Pecking":
                label = "pecking"
            else:
                if any(s < clip_end and e > clip_start for s, e in pecks):
                    continue
                label = label.lower() if args.keep_classes else "background"
            path = args.clips / f"{Path(name).stem}_{index:04d}_{label}.wav"
            with wave.open(str(path), "wb") as out:
                out.setnchannels(1)
                out.setsampwidth(2)
                out.setframerate(rate)
                out.writeframes(frames[first * 2:(first + length) * 2])
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            if digest in seen:  # e.g. two labels on the same moment
                path.unlink()
                duplicates += 1
                continue
            seen.add(digest)
            row = dict(sha256=digest,
                       group=group_of(name, args.group_by), label=label, source=name,
                       start_seconds=f"{clip_start:.4f}", duration_seconds=f"{length / rate:.4f}",
                       **measure(path))
            if writer is None:
                writer = csv.DictWriter(sys.stdout, fieldnames=list(row), lineterminator="\n")
                writer.writeheader()
            writer.writerow(row)
    print(f"Wrote {len(seen)} clips, skipped {duplicates} duplicates", file=sys.stderr)


if __name__ == "__main__":
    main()
