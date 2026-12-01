# ChickenSense baseline (2026-12-01)

First run of the existing three-feature, nearest-centroid pipeline on real labeled audio.

## Data

- Source: ChickenSense, Zenodo record 8212853 (CC BY 4.0), `Dataset/labeled/`: 36 recordings of 30 s, 48 kHz mono 16-bit, 3,319 labeled events.
- Sensor: a piezo vibration sensor on a bucket feeder, not an air microphone. The numbers say how well these features separate feeder vibrations, not how a barn microphone will do.
- `fetch_chickensense.py` downloads only bytes 0-48,354,035 of the 69 GB `Dataset.zip`. SHA-256 of that byte range: `cfc7ede8125240c8c8d3b68a21fde7f0be92e5fec0e3a630c92b9458693af838`.
- `cut_chickensense.py` (defaults) cut one 0.1 s clip centred on every event: 1,949 `pecking` and 1,337 `background` (519 silence, 352 singing, 499 anomaly, minus 33 that overlapped a peck). 3,286 clips in total.
- Groups: the 36 files come from 23 distinct 15-minute source recordings across 17 days. Default grouping holds out one source recording at a time; `--group-by day` holds out one day.

## Results: pecking vs background, one source recording held out at a time

| | predicted background | predicted pecking |
|---|---:|---:|
| observed background (1,337) | 706 | 631 |
| observed pecking (1,949) | 512 | 1,437 |

- Pecking recall 0.737 (95% group-bootstrap interval 0.61-0.84); background recall 0.528; balanced recall 0.633 (0.5 is chance).
- Precision of a pecking alert: 1,437 / 2,068 = 0.69, against 0.59 for always answering "pecking".
- False alerts: 631 in 5.5 min of clips, i.e. about 6,900 per monitored hour (interval 4,100-9,900). This rate is per hour of short, event-dense clips, every one a labeled event; it is not what a continuous monitor would see. Measuring that needs sliding-window scoring over whole recordings.
- Holding out a whole day instead gives the same numbers (pecking recall 0.737, 630 false alerts), so the grouping choice is not what limits the result.

## Four classes kept separate

Balanced recall 0.447 (chance 0.25). Pecking 0.654, singing 0.608, anomaly 0.410, silence 0.115. Silence is mostly called singing, and anomalies are mostly called pecking.

## Reading

Loudness, zero crossings and clipping get modestly above chance: pecks are louder (median RMS 0.0020 vs 0.0008) and lower-pitched (2,660 vs 4,570 crossings/s) than background, but the overlap is large. Clipping is always zero here and adds nothing. This is the baseline to beat with spectral-band and onset features.

## Reproduce

```
python fetch_chickensense.py chickensense
python cut_chickensense.py chickensense clips > chickensense.csv
python evaluate.py chickensense.csv --alert pecking --predictions predictions.csv
```
