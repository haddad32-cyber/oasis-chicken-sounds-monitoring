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

Loudness, zero crossings and clipping get modestly above chance: pecks are louder (median RMS 0.0020 vs 0.0008) and lower-pitched (2,660 vs 4,570 crossings/s) than background, but the overlap is large. Clipping is always zero here and adds nothing.

## Spectral-band and onset features

`monitor.py` now also measures the share of power in eight bands (0-250 Hz up to 16 kHz-Nyquist, in dB), the spectral centroid, and three onset measures on 5 ms frames (largest frame-to-frame rise, loudest frame over the median frame, and peak over RMS). `evaluate.py --features basic` still runs the original three, and reproduces the numbers above exactly.

Clip benchmark, same 3,286 clips and groups:

| | original 3 features | 15 features |
|---|---:|---:|
| pecking recall | 0.737 (0.61-0.84) | 0.810 (0.75-0.87) |
| background recall | 0.528 | 0.627 |
| balanced recall | 0.633 | 0.718 |
| false alerts (of 1,337 background clips) | 631 | 499 |

## Learned classifier: logistic regression with a tuned threshold

`evaluate.py --model logistic` replaces distance-to-class-average with L2-regularised logistic regression (numpy only, standardised features). For each held-out recording, the alert threshold is picked from out-of-group predictions on the other recordings only (nested leave-one-group-out), so the held-out recording never influences it.

Clip benchmark, same 3,286 clips and 23 groups:

| | centroid, 3 features | centroid, 15 features | logistic, 3 features | logistic, 15 features |
|---|---:|---:|---:|---:|
| pecking recall | 0.737 | 0.810 | 0.874 | 0.908 (0.88-0.93) |
| background recall | 0.528 | 0.627 | 0.476 | 0.805 |
| balanced recall | 0.633 | 0.718 | 0.675 | 0.856 |
| false-alert clips (of 1,337) | 631 | 499 | 700 | 261 |

The learned model only pays off with the richer features: it finds which bands and onset measures matter, which a class average cannot.

## Whole recordings: a real false-alert rate

`score_recordings.py` slides a 0.1 s window every 0.05 s across all 36 files (18 minutes of audio), each time using a model trained only on clips from the other source recordings. A flagged window that touches a labeled peck is a hit. Flagged windows that touch no peck merge into runs, and each run is one false alert. (An earlier version merged all flagged windows first, which let a model that flags everything look good; all numbers below use the stricter rule.) This assumes the annotators marked every peck in those files. Labeled pecks cover about 16% of the audio.

| | false alerts per hour | pecks caught | flagged windows that touch a peck | audio flagged |
|---|---:|---:|---:|---:|
| centroid, 3 features | 3,710 | 81% | 48% | 45% |
| centroid, 15 features | 2,793 | 83% | 58% | 38% |
| logistic, 15 features, threshold for best balanced recall | 5,057 | 99.6% | 53% | 59% |
| logistic, 15 features, tuned for at most 2,800 false alerts/h | 2,770 | 95% | 68% | 35% |
| logistic, 15 features, tuned for at most 1,000/h | 943 | 75% | 84% | 20% |
| logistic, 15 features, tuned for at most 300/h | 237 | 46% | 93% | 10% |
| logistic, 15 features, tuned for at most 100/h | 80 | 21% | 95% | 4% |

Thresholds for the capped rows are chosen on the other recordings' false-alert rate, then applied to the held-out one, so the achieved rates are honest out-of-sample numbers. At the same false-alert rate as the best centroid version, the learned model catches 95% of pecks instead of 83%. It can also be tuned quieter: at about 940 false alerts per hour (one every 4 seconds) it still catches three quarters of pecks. False alerts vary a lot between recordings (per-recording range 0 to 3,900 per hour at the 1,000 cap), so a deployment needs its own calibration recordings.

## Reproduce

```
python fetch_chickensense.py chickensense
python cut_chickensense.py chickensense clips > chickensense.csv
python evaluate.py chickensense.csv --alert pecking --predictions predictions.csv
python evaluate.py chickensense.csv --alert pecking --features basic --predictions /dev/null
python evaluate.py chickensense.csv --alert pecking --model logistic --predictions /dev/null
python score_recordings.py chickensense chickensense.csv --features basic
python score_recordings.py chickensense chickensense.csv --model logistic --max-false-per-hour 1000
```
