import argparse
from pathlib import Path
import wave
import numpy as np


def measure(path):
    energy = crossings = count = clipped = 0
    previous = None
    with wave.open(str(path), "rb") as audio:
        if audio.getsampwidth() != 2 or audio.getnchannels() != 1:
            raise ValueError("Use mono 16-bit PCM WAV")
        rate = audio.getframerate()
        while raw := audio.readframes(rate):
            samples = np.frombuffer(raw, dtype="<i2").astype(float) / 32768
            signs = samples < 0
            crossings += np.count_nonzero(signs[1:] != signs[:-1])
            if previous is not None:
                crossings += int(previous != signs[0])
            previous = signs[-1]
            clipped += np.count_nonzero(abs(samples) >= 32767 / 32768)
            energy += samples @ samples
            count += len(samples)
    if count < 2:
        raise ValueError("Need at least two samples")
    return {"rms": float(np.sqrt(energy / count)), "crossings_per_second": crossings * rate / count,
            "clipped_fraction": clipped / count}

if __name__ == "__main__":
    import hashlib
    import csv
    import sys
    parser = argparse.ArgumentParser(description="Extract one feature row per recording")
    parser.add_argument("recording", type=Path)
    parser.add_argument("--group", required=True, help="Farm, enclosure and recording session ID")
    parser.add_argument("--label", default="", help="Independently observed context")
    args = parser.parse_args()
    with args.recording.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    row = dict(sha256=digest, group=args.group, label=args.label, **measure(args.recording))
    writer = csv.DictWriter(sys.stdout, fieldnames=list(row), lineterminator="\n")
    writer.writeheader()
    writer.writerow(row)
