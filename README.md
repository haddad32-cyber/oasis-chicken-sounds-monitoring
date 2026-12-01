# Chicken sounds monitoring

**First question** Can a fixed microphone distinguish observed feeding activity from background barn sound across different days? Mark actual pecking using synchronized observation. Include feeder operation without pecking and fans running at different speeds. Log temperature, humidity, flock age, ventilation settings and mic gain. For later heat or fear studies, annotate visible panting or startle responses and contemporaneous conditions during routine husbandry.

On a Pi with a USB microphone and ALSA, run `arecord -D plughw:1,0 -f S16_LE -c 1 -r 44100 -d 30 session.wav` (adjust the device ID). Run `python monitor.py session.wav --group barn1-day1 --label pecking_observed > clip1.csv`. The extractor measures signal energy, zero crossings per second, clipping, the share of power in eight frequency bands, the spectral centroid and how sharply short-frame energy rises (onsets). Keep mic placement and gain fixed. These features include machinery and bird sounds alike.

[ChickenSense](https://zenodo.org/records/8212853) includes 3,319 annotated events from 36 selected recordings, suitable for benchmarking peck detection. Its audio comes from a piezo vibration sensor on a bucket feeder, not an air microphone, so treat it as a benchmark for the pipeline rather than for barn microphones. Its event labels require cutting and grouping clips by original recording before using this clip-level baseline:

```
python fetch_chickensense.py chickensense            # ~48 MB byte range of the 69 GB zip
python cut_chickensense.py chickensense clips > chickensense.csv
python evaluate.py chickensense.csv --alert pecking --predictions predictions.csv
```

`cut_chickensense.py` cuts a 0.1 s clip around every labeled event, calls pecking events `pecking` and silence, singing and anomaly events `background`, and gives each clip the 15-minute source recording as its group (`--group-by day` is stricter). `evaluate.py --model logistic` swaps the class averages for logistic regression with a threshold tuned on other recordings. `score_recordings.py chickensense chickensense.csv --model logistic --max-false-per-hour 1000` slides the model across the full recordings to count false alerts per hour of continuous audio. See [docs/chickensense-baseline.md](docs/chickensense-baseline.md) for the current numbers. The [Chick Call Dataset](https://zenodo.org/records/6655837) is a second acoustic resource. Check age and recording conditions before transferring results to adult birds.

## Field dataset and first study

Use one short clip per observation with fixed duration and acquisition settings. Give every continuous recording session one group ID, including all clips cut from it. Retain original media. In a field log keyed by the exported SHA-256, record UTC start time, site, enclosure, species, age or life stage, device position, sensor settings, observer, label definition, timestamped evidence, and environmental measurements with units. Mark uncertain observations and keep them out of training. Record quiet periods and equipment-only backgrounds as controls. Have a second observer independently score a subset and report agreement.

With Python 3.11+ and the packages in requirements.txt, run the command below from this project folder for each clip, using a unique CSV filename. Then run `python evaluate.py clip1.csv clip2.csv clip3.csv clip4.csv --alert pecking_observed` with your labeled files. The evaluator learns class averages from the other sessions, prints a prediction for each held-out clip (or writes them to `--predictions`), and reports class counts, the confusion matrix, per-class recall, and false alerts per monitored hour with group-bootstrap intervals. False alerts per hour need a `duration_seconds` column. Collect each class in multiple sessions. Reserve an entire later enclosure or farm for final testing. Report class counts, confusion matrix, per-class recall and false alerts per monitored hour, with uncertainty estimated across independent enclosures. Save the protocol, feature code version, dataset hashes and split assignments alongside results.

For a larger pilot, keep acquisition on a Raspberry Pi and benchmark a trained model on an NVIDIA Jetson before choosing hardware. A private Cloudflare R2 bucket could archive recordings by hash, with code and versioned protocols in GitHub. For sheep or camels, reuse the recording and evaluation workflow with fresh species-specific observations and independent validation.

## License

MIT, see [LICENSE](LICENSE).
