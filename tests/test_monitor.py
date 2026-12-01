import csv
import io
import wave
from contextlib import redirect_stdout

import numpy as np
import pytest

import monitor


def write_wav(path, samples, rate=8000, channels=1, width=2):
    with wave.open(str(path), "wb") as audio:
        audio.setnchannels(channels)
        audio.setsampwidth(width)
        audio.setframerate(rate)
        audio.writeframes(np.asarray(samples, dtype="<i2").tobytes())
    return path


def tone(freq=100, rate=8000, seconds=2.0, amplitude=0.25, offset=0.0):
    t = np.arange(int(rate * seconds)) / rate
    return np.round((amplitude * np.sin(2 * np.pi * freq * t + 0.1) + offset) * 32767)


def test_tone_features_rate_and_duration(tmp_path):
    result = monitor.measure(write_wav(tmp_path / "a.wav", tone()))
    assert result["sample_rate"] == 8000
    assert result["duration_s"] == pytest.approx(2.0)
    assert result["crossings_per_second"] == pytest.approx(200, abs=2)
    assert result["rms"] == pytest.approx(0.25 / np.sqrt(2), rel=0.01)
    assert result["clipped_fraction"] == 0
    assert result["dc_offset"] == pytest.approx(0, abs=1e-3)


def test_dc_offset_does_not_hide_zero_crossings(tmp_path):
    # Offset larger than the amplitude: raw signal never crosses zero.
    shifted = monitor.measure(write_wav(tmp_path / "b.wav", tone(amplitude=0.1, offset=0.3)))
    clean = monitor.measure(write_wav(tmp_path / "c.wav", tone(amplitude=0.1)))
    assert shifted["dc_offset"] == pytest.approx(0.3, abs=1e-3)
    assert shifted["crossings_per_second"] == pytest.approx(clean["crossings_per_second"], abs=2)
    assert shifted["rms"] == pytest.approx(clean["rms"], rel=0.01)


def test_crossings_across_chunk_boundaries(tmp_path):
    # Rate 8000 means 1 s chunks; 2.5 s exercises boundaries and a short last chunk.
    result = monitor.measure(write_wav(tmp_path / "d.wav", tone(seconds=2.5)))
    assert result["crossings_per_second"] == pytest.approx(200, abs=2)


def test_clipping_counted_on_raw_samples(tmp_path):
    samples = np.full(100, 32767)
    samples[::2] = 0
    result = monitor.measure(write_wav(tmp_path / "e.wav", samples))
    assert result["clipped_fraction"] == pytest.approx(0.5)


def test_rejects_stereo(tmp_path):
    with pytest.raises(ValueError, match="mono 16-bit"):
        monitor.measure(write_wav(tmp_path / "s.wav", np.zeros(20), channels=2))


def test_rejects_too_short(tmp_path):
    with pytest.raises(ValueError, match="at least two samples"):
        monitor.measure(write_wav(tmp_path / "t.wav", [0]))


def test_not_a_wav(tmp_path):
    path = tmp_path / "x.wav"
    path.write_bytes(b"not audio at all")
    with pytest.raises(ValueError, match="Could not read"):
        monitor.measure(path)


def test_missing_file(tmp_path):
    with pytest.raises(ValueError, match="not found"):
        monitor.measure(tmp_path / "nope.wav")


def test_cli_writes_row(tmp_path):
    path = write_wav(tmp_path / "a.wav", tone(seconds=1))
    out = io.StringIO()
    with redirect_stdout(out):
        monitor.main([str(path), "--group", "barn1-day1", "--label", "pecking"])
    row = next(csv.DictReader(io.StringIO(out.getvalue())))
    assert row["group"] == "barn1-day1"
    assert int(row["sample_rate"]) == 8000
    assert float(row["duration_s"]) == 1
    assert len(row["sha256"]) == 64


def test_cli_bad_file_exits_with_message(tmp_path):
    path = tmp_path / "x.wav"
    path.write_bytes(b"junk")
    with pytest.raises(SystemExit, match="^error: "):
        monitor.main([str(path), "--group", "g"])
