"""Record a fixed-length clip on a schedule and append its features to a CSV.

Works the same on a Raspberry Pi and an NVIDIA Jetson, because both record
from a USB microphone through ALSA's `arecord`. Fill in the `label` column
later for clips you actually observed; unlabeled rows are ignored by
evaluate.py.
"""
import argparse
import csv
import datetime
import shutil
import subprocess
import sys
import time
from pathlib import Path

from monitor import measure, sha256_of

FIELDS = ["sha256", "group", "label", "utc_start", "file", "rms", "crossings_per_second", "clipped_fraction",
          "dc_offset", "sample_rate", "duration_s"]


class OldLogError(Exception):
    """features.csv was written by an older version with different columns."""


def record_clip(path, device, seconds, rate):
    """Record one mono 16-bit WAV clip with arecord."""
    command = ["arecord", "-q", "-D", device, "-f", "S16_LE", "-c", "1", "-r", str(rate),
               "-d", str(seconds), str(path)]
    subprocess.run(command, check=True)


def append_row(csv_path, row):
    new = not csv_path.exists() or csv_path.stat().st_size == 0
    if not new:
        with csv_path.open(newline="", encoding="utf-8") as stream:
            header = next(csv.reader(stream), [])
        if header != FIELDS:
            raise OldLogError(f"{csv_path} has older columns. Rename it (for example to "
                              "features-old.csv) and start again; old clips can be re-measured with monitor.py.")
    with csv_path.open("a", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS, lineterminator="\n")
        if new:
            writer.writeheader()
        writer.writerow(row)


def take_one(args, recorder=record_clip, now=None):
    """Record, measure and log one clip. Returns the row written."""
    start = now or datetime.datetime.now(datetime.timezone.utc)
    day = start.strftime("%Y-%m-%d")
    folder = args.out / args.site / day
    folder.mkdir(parents=True, exist_ok=True)
    clip = folder / (start.strftime("%Y%m%dT%H%M%SZ") + ".wav")
    recorder(clip, args.device, args.seconds, args.rate)
    row = dict(sha256=sha256_of(clip), group=f"{args.site}-{day}", label="",
               utc_start=start.strftime("%Y-%m-%dT%H:%M:%SZ"), file=str(clip.relative_to(args.out)),
               **measure(clip))
    append_row(args.out / args.site / "features.csv", row)
    return row


def main(argv=None, recorder=record_clip, sleep=time.sleep):
    parser = argparse.ArgumentParser(description="Record clips on a schedule and log their features")
    parser.add_argument("--site", required=True, help="Farm and enclosure ID, e.g. farm1-barn2")
    parser.add_argument("--device", default="plughw:1,0", help="ALSA device; list them with `arecord -l`")
    parser.add_argument("--seconds", type=int, default=30, help="Clip length (keep it fixed)")
    parser.add_argument("--every", type=int, default=300, help="Seconds between clip starts")
    parser.add_argument("--rate", type=int, default=44100, help="Sample rate in Hz (keep it fixed)")
    parser.add_argument("--count", type=int, default=0, help="Stop after this many clips (0 = run forever)")
    parser.add_argument("--out", type=Path, default=Path("recordings"), help="Folder for clips and features.csv")
    parser.add_argument("--min-free-gb", type=float, default=2.0, help="Stop when free disk space drops below this")
    args = parser.parse_args(argv)
    if args.seconds <= 0 or args.every < args.seconds:
        parser.error("--every must be at least --seconds, and --seconds must be positive")
    args.out.mkdir(parents=True, exist_ok=True)
    taken = 0
    while args.count == 0 or taken < args.count:
        started = time.monotonic()
        if shutil.disk_usage(args.out).free < args.min_free_gb * 1e9:
            print("Disk almost full; stopping. Copy recordings off the device to continue.", file=sys.stderr)
            return 1
        try:
            row = take_one(args, recorder)
            print(f"{row['utc_start']} {row['file']} rms={row['rms']:.4f}", flush=True)
        except OldLogError as error:
            print(error, file=sys.stderr, flush=True)
            return 1
        except (OSError, ValueError, subprocess.CalledProcessError) as error:
            print(f"Recording failed: {error}", file=sys.stderr, flush=True)
        taken += 1
        if args.count == 0 or taken < args.count:
            sleep(max(0.0, args.every - (time.monotonic() - started)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
