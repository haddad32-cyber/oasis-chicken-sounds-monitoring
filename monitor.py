import argparse
from pathlib import Path
import wave
import numpy as np

# Frequency bands in Hz; the last one runs to the Nyquist frequency.
BANDS = (0, 250, 500, 1000, 2000, 4000, 8000, 16000)
FRAME_SECONDS = 0.005  # onset frames
FLOOR_DB = -100.0
BASIC = ("rms", "crossings_per_second", "clipped_fraction")


def read(path):
    """Return samples scaled to [-1, 1) and the sample rate of a mono 16-bit WAV."""
    with wave.open(str(path), "rb") as audio:
        if audio.getsampwidth() != 2 or audio.getnchannels() != 1:
            raise ValueError("Use mono 16-bit PCM WAV")
        rate = audio.getframerate()
        raw = audio.readframes(audio.getnframes())
    return np.frombuffer(raw, dtype="<i2").astype(float) / 32768, rate


def decibels(power):
    return np.maximum(10 * np.log10(np.maximum(power, 1e-30)), FLOOR_DB)


def features(samples, rate):
    """Level, zero crossings, clipping, spectral bands and onset strength of one clip."""
    count = len(samples)
    if count < 2:
        raise ValueError("Need at least two samples")
    signs = samples < 0
    energy = float(samples @ samples)
    row = {"rms": float(np.sqrt(energy / count)),
           "crossings_per_second": np.count_nonzero(signs[1:] != signs[:-1]) * rate / count,
           "clipped_fraction": np.count_nonzero(np.abs(samples) >= 32767 / 32768) / count}

    # Share of spectral power per band (in dB), and the spectral centroid.
    power = np.abs(np.fft.rfft(samples * np.hanning(count))) ** 2
    frequency = np.fft.rfftfreq(count, 1 / rate)
    total = power.sum() or 1e-30
    edges = [b for b in BANDS if b < rate / 2] + [rate / 2 + 1]
    for low, high in zip(edges[:-1], edges[1:]):
        name = f"band_{low}_{'nyquist' if high > rate / 2 else high}_db"
        row[name] = float(decibels(power[(frequency >= low) & (frequency < high)].sum() / total))
    row["centroid_hz"] = float((frequency * power).sum() / total)

    # Onsets: how sharply short-frame energy rises above the rest of the clip.
    frame = max(1, round(FRAME_SECONDS * rate))
    frames = samples[:count // frame * frame].reshape(-1, frame)
    level = decibels((frames ** 2).mean(axis=1)) if len(frames) else np.array([FLOOR_DB])
    row["onset_rise_db"] = float(np.diff(level).max()) if len(level) > 1 else 0.0
    row["peak_over_median_db"] = float(level.max() - np.median(level))
    peak = np.abs(samples).max()
    row["crest_db"] = float(20 * np.log10(peak / row["rms"])) if row["rms"] > 0 else 0.0
    return row


def measure(path):
    return features(*read(path))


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
