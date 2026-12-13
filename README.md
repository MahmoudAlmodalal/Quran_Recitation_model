# Qur’an Recitation Evaluation

A research scaffold for audio-based Qur’an recitation assessment. The repository contains YAML configuration, dataset preparation scripts, and research notes for proposed pronunciation, tajweed, and fluency scoring. It does not yet provide a validated scoring model or a runnable end-user app.

## Repository guide

- `configs/default.yaml`: audio and planned model, training, path, and app settings.
- `src/config.py`: configuration loader. The built-in default resolves from the repository; explicit relative paths resolve from the working directory.
- `scripts/`: dataset preparation tooling. Check the dataset terms and local storage requirements before downloading recordings.
- `tests/`: focused checks for configuration and preparation helpers.

## Verify the configuration without downloading audio

```sh
python -m venv .venv
source .venv/bin/activate
python -m pip install pytest PyYAML
python -m pytest -q tests/test_config.py
```

The audio preparation workflows use additional dependencies listed in `requirements.txt`. Passing the configuration tests does not measure recitation quality or validate the proposed assessment.
