# Chicken sounds monitoring

**First question** Can a fixed microphone distinguish observed feeding activity from background barn sound across different days? Mark actual pecking using synchronized observation. Include feeder operation without pecking and fans running at different speeds. Log temperature, humidity, flock age, ventilation settings and mic gain. For later heat or fear studies, annotate visible panting or startle responses and contemporaneous conditions during routine husbandry.

**New to this?** [SETUP.md](SETUP.md) is a step-by-step guide with a parts list for a Raspberry Pi 5 or an NVIDIA Jetson Orin Nano, ending with automatic recording. `python record.py --site farm1-barn1 --device plughw:1,0` records a 30-second clip every 5 minutes and appends its features to `recordings/farm1-barn1/features.csv`, grouped by site and UTC day.

To measure a single clip by hand on a Pi or Jetson with a USB microphone and ALSA, run `arecord -D plughw:1,0 -f S16_LE -c 1 -r 44100 -d 30 session.wav` (adjust the device ID), then `python monitor.py session.wav --group barn1-day1 --label pecking_observed > clip1.csv`. The extractor measures signal energy, zero crossings per second and clipping. It removes the recording's mean (microphone DC offset) before energy and zero crossings, and records `dc_offset`, `sample_rate` and `duration_s`. The evaluator does not use these three as features and refuses to compare clips recorded at different sample rates. Keep mic placement and gain fixed. These features include machinery and bird sounds alike.

[ChickenSense](https://zenodo.org/records/8212853) includes 3,319 annotated events from 36 selected recordings, suitable for benchmarking peck detection. Its event labels require cutting and grouping clips by original recording before using this clip-level baseline. The [Chick Call Dataset](https://zenodo.org/records/6655837) is a second acoustic resource. Check age and recording conditions before transferring results to adult birds.

## Field dataset and first study

Use one short clip per observation with fixed duration and acquisition settings. Give every continuous recording session one group ID, including all clips cut from it. Retain original media. In a field log keyed by the exported SHA-256, record UTC start time, site, enclosure, species, age or life stage, device position, sensor settings, observer, label definition, timestamped evidence, and environmental measurements with units. Mark uncertain observations and keep them out of training. Record quiet periods and equipment-only backgrounds as controls. Have a second observer independently score a subset and report agreement.

With Python 3.10+ and the packages in requirements.txt, run the command above from this project folder for each clip, using a unique CSV filename. Then run `python evaluate.py clip1.csv clip2.csv clip3.csv clip4.csv` with your labeled files. The evaluator learns class averages from the other sessions, predicts each held-out clip, and prints class counts, the confusion matrix, per-class recall and false alerts per monitored hour. A false alert for a class is a clip predicted as that class whose observed label differs; the hours are the summed `duration_s` of the evaluated clips. Add `--predictions predictions.csv` to save the per-clip predictions. Collect each class in multiple sessions. Reserve an entire later enclosure or farm for final testing. Report class counts, confusion matrix, per-class recall and false alerts per monitored hour, with uncertainty estimated across independent enclosures. Save the protocol, feature code version, dataset hashes and split assignments alongside results.

For a larger pilot, keep acquisition on a Raspberry Pi and benchmark a trained model on an NVIDIA Jetson before choosing hardware. A private Cloudflare R2 bucket could archive recordings by hash, with code and versioned protocols in GitHub. For sheep or camels, reuse the recording and evaluation workflow with fresh species-specific observations and independent validation.

## Tests

Run `pip install -r requirements.txt pytest` and then `python -m pytest`. GitHub runs the same tests on Python 3.10 and 3.13 for every pull request.

## License

MIT, see [LICENSE](LICENSE).
