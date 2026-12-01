import argparse
import hashlib
from pathlib import Path
import wave
import numpy as np

FULL_SCALE = 32768


def _chunks(audio, rate):
    audio.rewind()
    while raw := audio.readframes(rate):
        yield np.frombuffer(raw, dtype="<i2").astype(float) / FULL_SCALE


def measure(path):
    """Return sound features plus the sample rate and duration of a clip.

    The recording's mean (DC offset, common with cheap USB microphones) is
    removed before computing RMS and zero crossings, so a constant offset
    does not hide crossings or inflate energy. Clipping uses raw samples.
    """
    path = Path(path)
    if not path.is_file():
        raise ValueError(f"Recording not found: {path}")
    try:
        audio = wave.open(str(path), "rb")
    except (wave.Error, EOFError) as error:
        raise ValueError(f"Could not read {path} as WAV: {error}") from None
    with audio:
        if audio.getsampwidth() != 2 or audio.getnchannels() != 1:
            raise ValueError("Use mono 16-bit PCM WAV")
        rate = audio.getframerate()
        # First pass: DC offset and clipping on raw samples.
        total = count = clipped = 0
        for samples in _chunks(audio, rate):
            total += samples.sum()
            clipped += np.count_nonzero(np.abs(samples) >= (FULL_SCALE - 1) / FULL_SCALE)
            count += len(samples)
        if count < 2:
            raise ValueError("Need at least two samples")
        offset = total / count
        # Second pass: energy and zero crossings around the mean.
        energy = crossings = 0
        previous = None
        for samples in _chunks(audio, rate):
            samples = samples - offset
            signs = samples < 0
            crossings += np.count_nonzero(signs[1:] != signs[:-1])
            if previous is not None:
                crossings += int(previous != signs[0])
            previous = signs[-1]
            energy += samples @ samples
    return {"rms": float(np.sqrt(energy / count)), "crossings_per_second": crossings * rate / count,
            "clipped_fraction": clipped / count, "dc_offset": float(offset),
            "sample_rate": rate, "duration_s": count / rate}


def sha256_of(path):
    """SHA-256 of a file, read in chunks (works on Python 3.10, e.g. Jetson JetPack 6)."""
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def main(argv=None):
    import csv
    import sys
    parser = argparse.ArgumentParser(description="Extract one feature row per recording")
    parser.add_argument("recording", type=Path)
    parser.add_argument("--group", required=True, help="Farm, enclosure and recording session ID")
    parser.add_argument("--label", default="", help="Independently observed context")
    args = parser.parse_args(argv)
    try:
        features = measure(args.recording)
        digest = sha256_of(args.recording)
    except (ValueError, OSError) as error:
        raise SystemExit(f"error: {error}") from None
    row = dict(sha256=digest, group=args.group, label=args.label, **features)
    writer = csv.DictWriter(sys.stdout, fieldnames=list(row), lineterminator="\n")
    writer.writeheader()
    writer.writerow(row)


if __name__ == "__main__":
    main()
