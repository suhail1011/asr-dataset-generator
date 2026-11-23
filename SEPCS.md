# ASR Dataset Recorder — Specification

## 1. Objective

Build a small Python command-line application for recording a personal ASR evaluation dataset.

The user provides a `.txt` file containing sentences, one per line. The application displays each sentence and allows the user to record it using the `SPACE` key.

Each sentence produces one WAV file paired with its exact reference transcript.

The exported dataset must be directly compatible with Hugging Face Datasets.

The dataset will be used to evaluate an NVIDIA Nemotron ASR model before and after fine-tuning.

## 2. Design Principles

- Keep the application as simple as possible.
- Python CLI only; no GUI.
- Local execution only.
- No backend, database, or cloud services.
- One sentence per recording.
- Automatic file naming.
- Automatic progress persistence.
- Hugging Face-compatible dataset export.
- Minimal dependencies.

## 3. Technology

Use:

- Python 3.11+
- `sounddevice` for microphone recording.
- `soundfile` for WAV encoding.
- `numpy` for audio buffers.
- Standard Python libraries for file and metadata management.
- `datasets` for export validation.

## 4. Usage

Example:

```bash
python recorder.py sentences.txt \
    --output ./my-dataset \
    --sample-rate 16000
```

Optional arguments:

- `--sample-rate`: Audio sample rate (default: `16000`).
- `--device`: Microphone device.
- `--speaker-id`: Speaker identifier (default: `speaker_001`).
- `--language`: Language code (default: `en`).

## 5. Input Format

Provide a UTF-8 text file containing one sentence per line.

Example:

```text
Let's refactor the authentication middleware.
The PostgreSQL connection pool is exhausted.
Deploy the FastAPI application using Docker.
Configure the Kubernetes deployment using Helm.
The useEffect hook triggers another render.
```

Requirements:

- Ignore empty lines.
- Preserve transcript text exactly.
- Assign stable sequential IDs.
- One sentence per recording.

## 6. Recording Interface

Display a simple terminal interface:

```text
========================================
         ASR DATASET RECORDER
========================================

Dataset: my-dataset
Progress: 41 / 200

----------------------------------------
SENTENCE 42

"Let's refactor the authentication
middleware in our FastAPI application."
----------------------------------------

SPACE     Start / stop recording
R         Re-record current sentence
N         Next / skip sentence
P         Previous sentence
Q         Quit

Status: READY
```

### Keyboard Controls

| Key | Action |
| --- | --- |
| `SPACE` | Start recording |
| `SPACE` | Stop recording and save |
| `R` | Re-record current sentence |
| `N` | Skip current sentence |
| `P` | Previous sentence |
| `Q` | Quit and save progress |

### Recording Workflow

1. Display the current sentence.
2. `SPACE` starts recording.
3. `SPACE` stops recording.
4. Save the audio as a WAV file.
5. Automatically advance to the next sentence.
6. Wait for the user before starting the next recording.

Display the recording duration and recording status.

### Important Implementation Detail

Use a background recording thread and non-blocking keyboard input so `SPACE` can stop recording reliably while audio capture is active.

- Do not block the audio recording callback while waiting for keyboard input.
- Keep keyboard handling and audio capture independent.

## 7. Audio Requirements

- WAV format.
- Mono.
- 16-bit PCM.
- Default sample rate: 16,000 Hz.
- Configurable sample rate.
- No lossy compression.
- No automatic noise reduction.
- No automatic audio enhancement.

Never silently overwrite existing recordings.

## 8. Recording Management

Support:

- Re-recording an existing sentence.
- Skipping a sentence.
- Navigating backwards and forwards.
- Automatic progress persistence.
- Resuming an interrupted session.

Save progress in a simple JSON file. No database is necessary.

A recording should only be marked as completed after its WAV file has been successfully written and validated.

## 9. Dataset Structure

Use the following directory structure:

```text
my-dataset/
├── sentences.txt
├── progress.json
├── audio/
│   ├── 000001.wav
│   ├── 000002.wav
│   └── ...
└── hf_export/
    ├── README.md
    └── test/
        ├── metadata.csv
        └── audio/
            ├── 000001.wav
            ├── 000002.wav
            └── ...
```

## 10. Hugging Face Compatibility

The export must follow the official Hugging Face AudioFolder format.

Documentation:

<https://huggingface.co/docs/datasets/audio_dataset>

Generate `metadata.csv` inside `hf_export/test/`.

Example:

```csv
file_name,text,id,speaker_id,language
audio/000001.wav,"Let's refactor the authentication middleware.",000001,speaker_001,en
audio/000002.wav,"The PostgreSQL connection pool is exhausted.",000002,speaker_001,en
```

Requirements:

- `file_name` must contain relative audio paths.
- `text` must contain the exact reference transcript.
- The audio must be recognized as an `Audio` feature.
- Only successfully recorded sentences should be exported.
- Use the `test` split.
- Do not automatically create training or validation splits.
- Generate a basic Hugging Face dataset README.
- Do not upload or publish the dataset.

The following code must work:

```python
from datasets import load_dataset

dataset = load_dataset(
    "audiofolder",
    data_dir="./my-dataset/hf_export",
)

test = dataset["test"]

print(test[0]["audio"])
print(test[0]["text"])
```

## 11. Validation

Before export, verify:

- Every transcript has a corresponding audio file.
- All audio files are readable.
- Audio is mono.
- Sample rates match the configured value.
- Audio files use the expected PCM encoding.
- No duplicate IDs or filenames exist.
- No empty transcripts exist.
- Skipped and incomplete sentences are excluded.
- All metadata paths are valid.

Run an actual Hugging Face dataset-loading test after export.

Prevent export if validation fails.

## 12. Project Structure

Keep the source code minimal:

```text
asr-recorder/
├── recorder.py
├── requirements.txt
└── README.md
```

Avoid unnecessary modules and abstractions.

## 13. Out of Scope

Do not implement:

- GUI or web interface.
- Automatic transcription.
- ASR inference.
- Nemotron integration.
- Model fine-tuning.
- Database.
- Cloud storage.
- Dataset publishing.
- Automatic transcript correction.
- Multi-speaker support.
- Audio enhancement.

## 14. Definition of Done

The application is complete when I can:

- Supply a text file containing sentences.
- Run one Python command.
- Read each sentence in the terminal.
- Press `SPACE` to start recording and `SPACE` again to stop.
- Automatically save each recording as a WAV file.
- Re-record, skip, and navigate sentences.
- Quit and resume without losing progress.
- Export a Hugging Face-compatible evaluation dataset.
- Load the exported dataset using `datasets.load_dataset("audiofolder", ...)`.

**Priority: simplicity and reliability.**

Build the smallest implementation that satisfies these requirements. Avoid adding features that are not explicitly requested.
