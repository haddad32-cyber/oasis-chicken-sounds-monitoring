import csv
import datetime
import hashlib
import subprocess
import sys
import tempfile
import unittest
import wave
from pathlib import Path
from unittest import mock

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import monitor  # noqa: E402
import record  # noqa: E402


def write_tone(path, amplitude, freq, seconds=1, rate=8000):
    t = np.arange(rate * seconds) / rate
    samples = (amplitude * np.sin(2 * np.pi * freq * t) * 32767).astype("<i2")
    with wave.open(str(path), "wb") as clip:
        clip.setnchannels(1)
        clip.setsampwidth(2)
        clip.setframerate(rate)
        clip.writeframes(samples.tobytes())


class RecordTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.out = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def test_sha256_matches_hashlib(self):
        path = self.out / "a.wav"
        write_tone(path, 0.5, 440)
        self.assertEqual(monitor.sha256_of(path), hashlib.sha256(path.read_bytes()).hexdigest())

    def test_loop_records_and_logs_each_clip(self):
        tones = iter([(0.5, 440), (0.1, 100)])

        def fake(path, device, seconds, rate):
            self.assertEqual((device, seconds, rate), ("plughw:2,0", 5, 8000))
            write_tone(path, *next(tones))

        code = record.main(["--site", "barn1", "--device", "plughw:2,0", "--seconds", "5", "--every", "5",
                            "--rate", "8000", "--count", "2", "--out", str(self.out)],
                           recorder=fake, sleep=lambda s: None)
        self.assertEqual(code, 0)
        with open(self.out / "barn1" / "features.csv", newline="") as stream:
            rows = list(csv.DictReader(stream))
        self.assertEqual(len(rows), 2)
        self.assertEqual(list(rows[0]), record.FIELDS)
        self.assertTrue(rows[0]["group"].startswith("barn1-"))
        self.assertEqual(rows[0]["label"], "")
        self.assertTrue((self.out / rows[0]["file"]).exists())
        self.assertGreater(float(rows[0]["rms"]), float(rows[1]["rms"]))

    def test_failed_recording_is_reported_and_loop_continues(self):
        def broken(path, *rest):
            raise subprocess.CalledProcessError(1, "arecord")

        with mock.patch("sys.stderr"):
            code = record.main(["--site", "b", "--count", "2", "--out", str(self.out)],
                               recorder=broken, sleep=lambda s: None)
        self.assertEqual(code, 0)
        self.assertFalse((self.out / "b" / "features.csv").exists())

    def test_stops_on_log_with_older_columns(self):
        old = "sha256,group,label,rms\n"
        (self.out / "b").mkdir()
        (self.out / "b" / "features.csv").write_text(old)
        with mock.patch("sys.stderr"):
            code = record.main(["--site", "b", "--rate", "8000", "--count", "3", "--out", str(self.out)],
                               recorder=lambda p, *r: write_tone(p, 0.5, 440), sleep=lambda s: None)
        self.assertEqual(code, 1)
        self.assertEqual((self.out / "b" / "features.csv").read_text(), old)

    def test_stops_when_disk_is_full(self):
        with mock.patch("shutil.disk_usage", return_value=mock.Mock(free=0)), mock.patch("sys.stderr"):
            code = record.main(["--site", "b", "--out", str(self.out)], recorder=None, sleep=lambda s: None)
        self.assertEqual(code, 1)

    def test_rejects_interval_shorter_than_clip(self):
        with self.assertRaises(SystemExit), mock.patch("sys.stderr"):
            record.main(["--site", "b", "--seconds", "30", "--every", "10"])

    def test_evaluate_reads_logged_features(self):
        args = mock.Mock(out=self.out, site="barn1", device="d", seconds=1, rate=8000)
        for day in (1, 2):
            for label, tone in (("pecking", (0.5, 2000 + day)), ("background", (0.05, 100 + day))):
                when = datetime.datetime(2030, 1, day, 12, 0, 0 if label == "pecking" else 30,
                                         tzinfo=datetime.timezone.utc)
                row = record.take_one(args, lambda p, *r, tone=tone: write_tone(p, *tone), now=when)
                self.assertEqual(row["group"], f"barn1-2030-01-0{day}")
        csv_path = self.out / "barn1" / "features.csv"
        text = csv_path.read_text()
        rows = list(csv.DictReader(text.splitlines()))
        for row in rows:
            row["label"] = "pecking" if float(row["rms"]) > 0.1 else "background"
        with open(csv_path, "w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=record.FIELDS)
            writer.writeheader()
            writer.writerows(rows)
        predictions = self.out / "predictions.csv"
        subprocess.run([sys.executable, str(ROOT / "evaluate.py"), str(csv_path), "--predictions", str(predictions)],
                       capture_output=True, text=True, check=True)
        lines = list(csv.reader(predictions.read_text().splitlines()))[1:]
        self.assertEqual(len(lines), 4)
        self.assertTrue(all(observed == predicted for _, _, observed, predicted in lines))


if __name__ == "__main__":
    unittest.main()
