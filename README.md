# ASR Dataset Recorder

A minimal Python terminal application for recording a personal ASR evaluation
dataset and exporting it in Hugging Face AudioFolder format.

## Install

Python 3.11 or newer is required. The computer also needs a working microphone
and, on Linux, the PortAudio runtime library.

Install the exact locked dependencies:

```bash
uv sync --frozen
```

Run project commands through `uv`; no manual virtual-environment activation or
`pip install` step is required.

## Use

Create a UTF-8 text file containing one sentence per non-empty line, then run:

```bash
uv run python recorder.py sentences.txt \
  --output ./my-dataset \
  --sample-rate 16000 \
  --speaker-id speaker_001 \
  --language en
```

Use `SPACE` to start and stop a recording. `R` prepares the current sentence
for an explicit re-recording, `N` skips or advances, `P` moves back, and `Q`
quits without exporting. Audio is saved as 16-bit PCM mono WAV. Progress is
written after every state change, so the same command resumes an interrupted
session. An existing recording is never replaced unless `R` was pressed first.

Choose an input device with `--device NAME_OR_NUMBER`; list devices with:

```bash
uv run python -c "import sounddevice as sd; print(sd.query_devices())"
```

On Linux, if `SPACE` is not detected, run the command in a real interactive
terminal rather than a redirected shell.

## Dataset

Export is a separate, explicit operation. This validates and creates
`OUTPUT/hf_export/test/metadata.csv` and an `audio/` directory containing only
completed recordings. The export is loaded with Hugging Face `datasets` before
being installed as the final export. Run it with:

```bash
uv run python recorder.py sentences.txt --output ./my-dataset --export-only
```

Load the result with:

```bash
uv run --frozen python - <<'PY'
from datasets import load_dataset

dataset = load_dataset("audiofolder", data_dir="./my-dataset/hf_export")
print(dataset["test"][0]["audio"])
print(dataset["test"][0]["text"])
PY
```

## Structure

```text
my-dataset/
├── sentences.txt
├── progress.json
├── audio/
│   └── 000001.wav
└── hf_export/
    ├── README.md
    └── test/
        ├── metadata.csv
        └── audio/
            └── 000001.wav
```

Skipped and unfinished sentences are not exported. Sample rate, speaker, and
language must match the original settings when resuming.

## Development checks

```bash
uv run --frozen python -m unittest discover -s tests
```
