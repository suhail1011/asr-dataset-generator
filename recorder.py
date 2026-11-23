#!/usr/bin/env python3
"""Terminal recorder for building a small AudioFolder ASR dataset."""

from __future__ import annotations

import argparse
import csv
import json
import os
import shutil
import sys
import threading
import time
from collections import deque
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterator

import numpy as np
import soundfile as sf
import sounddevice as sd


DEFAULT_SAMPLE_RATE = 16_000
STATUS_PENDING = "pending"
STATUS_SKIPPED = "skipped"
STATUS_COMPLETED = "completed"
VALID_STATUSES = {STATUS_PENDING, STATUS_SKIPPED, STATUS_COMPLETED}
NON_TTY_KEYS: deque[str] = deque()
NON_TTY_PARTIAL = ""


class RecorderError(RuntimeError):
    """An expected, user-actionable recorder failure."""


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Record sentences as an ASR evaluation dataset."
    )
    parser.add_argument("sentences", type=Path, help="UTF-8 file, one sentence per line")
    parser.add_argument("--output", type=Path, default=Path("./my-dataset"))
    parser.add_argument("--sample-rate", type=int, default=DEFAULT_SAMPLE_RATE)
    parser.add_argument("--device", help="sounddevice input device name or number")
    parser.add_argument("--speaker-id", default="speaker_001")
    parser.add_argument("--language", default="en")
    parser.add_argument(
        "--export-only",
        action="store_true",
        help="validate and export recorded progress without opening the recorder",
    )
    args = parser.parse_args(argv)
    if args.sample_rate <= 0:
        parser.error("--sample-rate must be greater than zero")
    if not args.speaker_id or not args.language:
        parser.error("--speaker-id and --language cannot be empty")
    return args


def read_sentences(path: Path) -> list[str]:
    try:
        with path.open("r", encoding="utf-8") as source:
            sentences = [
                line.rstrip("\r\n")
                for line in source
                if line.rstrip("\r\n").strip()
            ]
    except (OSError, UnicodeError) as exc:
        raise RecorderError(f"Cannot read sentences from {path}: {exc}") from exc
    if not sentences:
        raise RecorderError(f"No sentences found in {path}.")
    return sentences


def make_records(sentences: list[str]) -> list[dict[str, str]]:
    return [
        {"id": f"{index:06d}", "text": text, "status": STATUS_PENDING}
        for index, text in enumerate(sentences, start=1)
    ]


def _timestamp() -> str:
    return datetime.now(timezone.utc).isoformat()


def save_json_atomic(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as target:
        json.dump(value, target, ensure_ascii=False, indent=2)
        target.write("\n")
    os.replace(temporary, path)


class DatasetSession:
    def __init__(
        self,
        source: Path,
        output: Path,
        sample_rate: int,
        speaker_id: str,
        language: str,
    ) -> None:
        self.source = source
        self.output = output
        self.audio_dir = output / "audio"
        self.progress_path = output / "progress.json"
        self.sample_rate = sample_rate
        self.speaker_id = speaker_id
        self.language = language
        self.sentences = read_sentences(source)
        self.records = make_records(self.sentences)
        self.current_index = 0
        self._load_or_initialize()

    def _load_or_initialize(self) -> None:
        self.output.mkdir(parents=True, exist_ok=True)
        self.audio_dir.mkdir(parents=True, exist_ok=True)
        source_copy = self.output / "sentences.txt"

        if self.progress_path.exists():
            self._load_progress()
        else:
            if any(self.audio_dir.iterdir()):
                raise RecorderError(
                    f"{self.audio_dir} is not empty but progress.json is missing. "
                    "Refusing to overwrite recordings."
                )
            self._copy_source(source_copy)
            self.save()
            return

        expected = make_records(self.sentences)
        if [(r["id"], r["text"]) for r in self.records] != [
            (r["id"], r["text"]) for r in expected
        ]:
            raise RecorderError(
                "The input sentences do not match progress.json. "
                "Use a new output directory or restore the original input."
            )
        self._copy_source(source_copy)
        self._reconcile_audio()

    def _copy_source(self, destination: Path) -> None:
        if self.source.resolve() != destination.resolve():
            shutil.copy2(self.source, destination)

    def _load_progress(self) -> None:
        try:
            with self.progress_path.open("r", encoding="utf-8") as source:
                progress = json.load(source)
            records = progress["records"]
            if not isinstance(records, list) or not all(
                isinstance(record, dict)
                and isinstance(record.get("id"), str)
                and isinstance(record.get("text"), str)
                and record.get("status") in VALID_STATUSES
                for record in records
            ):
                raise ValueError("invalid records")
            self.records = records
            self.current_index = max(
                0, min(int(progress.get("current_index", 0)), len(records) - 1)
            )
            self._check_resume_setting("sample_rate", self.sample_rate, progress)
            self._check_resume_setting("speaker_id", self.speaker_id, progress)
            self._check_resume_setting("language", self.language, progress)
        except (OSError, UnicodeError, json.JSONDecodeError, KeyError, TypeError, ValueError) as exc:
            raise RecorderError(f"Cannot resume from {self.progress_path}: {exc}") from exc

    @staticmethod
    def _check_resume_setting(name: str, supplied: object, progress: dict) -> None:
        previous = progress.get(name)
        if previous != supplied:
            raise RecorderError(
                f"--{name.replace('_', '-')} is {supplied!r}, but this dataset "
                f"was started with {previous!r}."
            )

    def _reconcile_audio(self) -> None:
        changed = False
        for record in self.records:
            if record["status"] == STATUS_COMPLETED and not self.audio_path(record).is_file():
                record["status"] = STATUS_PENDING
                changed = True
        if changed:
            self.save()

    def save(self) -> None:
        progress = {
            "version": 1,
            "sample_rate": self.sample_rate,
            "speaker_id": self.speaker_id,
            "language": self.language,
            "source_file": self.source.name,
            "current_index": self.current_index,
            "records": self.records,
            "updated_at": _timestamp(),
        }
        save_json_atomic(self.progress_path, progress)

    def audio_path(self, record: dict[str, str]) -> Path:
        return self.audio_dir / f"{record['id']}.wav"

    @property
    def current(self) -> dict[str, str]:
        return self.records[self.current_index]

    @property
    def completed_count(self) -> int:
        return sum(record["status"] == STATUS_COMPLETED for record in self.records)

    def move(self, delta: int) -> None:
        self.current_index = max(
            0, min(self.current_index + delta, len(self.records) - 1)
        )
        self.save()

    def skip_current(self) -> None:
        if self.current["status"] != STATUS_COMPLETED:
            self.current["status"] = STATUS_SKIPPED
        self.move(1)

    def complete_current(self, path: Path) -> None:
        validate_audio_file(path, self.sample_rate)
        destination = self.audio_path(self.current)
        backup = (
            destination.with_name(f".{destination.name}.{time.time_ns()}.backup")
            if destination.exists()
            else None
        )
        previous_status = self.current["status"]
        previous_index = self.current_index
        if backup is not None:
            shutil.copy2(destination, backup)
        try:
            os.replace(path, destination)
            self.current["status"] = STATUS_COMPLETED
            if self.current_index < len(self.records) - 1:
                self.current_index += 1
            self.save()
        except Exception as error:
            self.current["status"] = previous_status
            self.current_index = previous_index
            try:
                if backup is not None:
                    os.replace(backup, destination)
                elif destination.exists():
                    destination.unlink()
            except OSError as rollback_error:
                recovery_path = backup if backup is not None else destination
                raise RecorderError(
                    "Could not save the recording, and rollback also failed. "
                    f"Audio data remains at {recovery_path}: {rollback_error}"
                ) from error
            raise
        if backup is not None:
            try:
                backup.unlink()
            except OSError as exc:
                print(
                    f"Warning: could not remove old recording backup {backup}: {exc}",
                    file=sys.stderr,
                )


class AudioCapture:
    def __init__(self, sample_rate: int, device: str | None) -> None:
        self.sample_rate = sample_rate
        self.device = device
        self._chunks: list[np.ndarray] = []
        self._errors: list[str] = []
        self._stream: sd.InputStream | None = None
        self._lock = threading.Lock()
        self.started_at = 0.0

    def _callback(self, indata, frames, time_info, status) -> None:
        if status:
            self._errors.append(str(status))
        with self._lock:
            self._chunks.append(indata.copy().reshape(-1))

    def start(self) -> None:
        try:
            stream = sd.InputStream(
                samplerate=self.sample_rate,
                channels=1,
                dtype="float32",
                callback=self._callback,
                device=self.device,
            )
            stream.start()
        except Exception as exc:
            raise RecorderError(f"Cannot start audio recording: {exc}") from exc
        self._stream = stream
        self.started_at = time.monotonic()

    @property
    def recording(self) -> bool:
        return self._stream is not None

    @property
    def duration(self) -> float:
        return time.monotonic() - self.started_at if self.recording else 0.0

    def _close_stream(self) -> None:
        stream = self._stream
        if stream is None:
            raise RecorderError("No recording is in progress.")
        try:
            stream.stop()
        finally:
            stream.close()
            self._stream = None

    def abort(self) -> None:
        if not self.recording:
            return
        self._close_stream()
        self._chunks.clear()
        self._errors.clear()

    def stop(self, destination: Path) -> None:
        self._close_stream()
        with self._lock:
            audio = np.concatenate(self._chunks) if self._chunks else np.array([], dtype=np.float32)
        if self._errors:
            errors = "; ".join(self._errors)
            self._chunks.clear()
            self._errors.clear()
            raise RecorderError(
                "The recording failed due to audio backend errors: "
                f"{errors}. Record this sentence again."
            )
        if len(audio) == 0:
            raise RecorderError("The recording contained no audio.")
        temporary = destination.with_name(f".{destination.stem}.recording.wav")
        sf.write(temporary, audio, self.sample_rate, subtype="PCM_16")
        self._chunks.clear()
        self._errors.clear()


def validate_audio_file(path: Path, expected_sample_rate: int) -> None:
    if not path.is_file():
        raise RecorderError(f"Missing audio file: {path}")
    try:
        info = sf.info(path)
        with sf.SoundFile(path) as audio:
            if len(audio) == 0:
                raise RecorderError(f"Empty audio file: {path}")
    except RecorderError:
        raise
    except Exception as exc:
        raise RecorderError(f"Unreadable WAV file {path}: {exc}") from exc
    if info.format != "WAV" or info.subtype != "PCM_16":
        raise RecorderError(f"{path} is not 16-bit PCM WAV audio.")
    if info.channels != 1:
        raise RecorderError(f"{path} is not mono.")
    if info.samplerate != expected_sample_rate:
        raise RecorderError(
            f"{path} has sample rate {info.samplerate}, expected {expected_sample_rate}."
        )


def read_metadata(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as source:
        return list(csv.DictReader(source))


def validate_session_for_export(session: DatasetSession) -> list[dict[str, str]]:
    seen_ids: set[str] = set()
    seen_files: set[str] = set()
    completed: list[dict[str, str]] = []
    for record in session.records:
        record_id = record["id"]
        filename = f"{record_id}.wav"
        if record_id in seen_ids or filename in seen_files:
            raise RecorderError(f"Duplicate recording ID or filename: {filename}")
        seen_ids.add(record_id)
        seen_files.add(filename)
        if not record["text"].strip():
            raise RecorderError(f"Sentence {record_id} has an empty transcript.")
        if record["status"] != STATUS_COMPLETED:
            continue
        validate_audio_file(session.audio_path(record), session.sample_rate)
        completed.append(record)
    if not completed:
        raise RecorderError("There are no completed recordings to export.")
    return completed


def write_export_readme(session: DatasetSession, destination: Path) -> None:
    destination.write_text(
        """---
language:
  - {language}
license: other
task_categories:
  - automatic-speech-recognition
configs:
  - config_name: default
    data_files:
      - split: test
        path: test/metadata.csv
---

# {name}

Locally recorded ASR evaluation data in Hugging Face AudioFolder format.

Speaker: `{speaker_id}`
Sample rate: `{sample_rate}` Hz
Encoding: 16-bit PCM mono WAV

Load with:

```python
from datasets import load_dataset

dataset = load_dataset("audiofolder", data_dir="{export_name}")
test = dataset["test"]
```
""".format(
            language=session.language,
            name=session.output.name,
            speaker_id=session.speaker_id,
            sample_rate=session.sample_rate,
            export_name=session.output / "hf_export",
        ),
        encoding="utf-8",
    )


def validate_hf_dataset(export_dir: Path) -> None:
    try:
        from datasets import DatasetDict, load_dataset
        from datasets.features import Audio
    except ImportError as exc:
        raise RecorderError(
            "The 'datasets' package is required for export validation. "
            "Install requirements.txt first."
        ) from exc
    try:
        dataset = load_dataset("audiofolder", data_dir=str(export_dir))
        if not isinstance(dataset, DatasetDict) or "test" not in dataset:
            raise RuntimeError("the audiofolder loader did not create a test split")
        if not isinstance(dataset["test"].features.get("audio"), Audio):
            raise RuntimeError("the audio column is not an Audio feature")
        first = dataset["test"][0]
        if not first["audio"] or not first["text"]:
            raise RuntimeError("the first exported row is incomplete")
    except Exception as exc:
        raise RecorderError(f"Hugging Face dataset-loading validation failed: {exc}") from exc


def export_dataset(session: DatasetSession) -> Path:
    completed = validate_session_for_export(session)
    staging = session.output / ".hf_export.staging"
    previous = session.output / ".hf_export.previous"
    export_dir = session.output / "hf_export"
    if staging.exists():
        shutil.rmtree(staging)
    if previous.exists():
        if export_dir.exists():
            shutil.rmtree(previous)
        else:
            os.replace(previous, export_dir)
    test_dir = staging / "test"
    target_audio = test_dir / "audio"
    target_audio.mkdir(parents=True)

    metadata = []
    for record in completed:
        filename = f"audio/{record['id']}.wav"
        destination = target_audio / f"{record['id']}.wav"
        shutil.copy2(session.audio_path(record), destination)
        metadata.append(
            {
                "file_name": filename,
                "text": record["text"],
                "id": record["id"],
                "speaker_id": session.speaker_id,
                "language": session.language,
            }
        )
    metadata_path = test_dir / "metadata.csv"
    with metadata_path.open("w", encoding="utf-8", newline="") as target:
        writer = csv.DictWriter(
            target, fieldnames=["file_name", "text", "id", "speaker_id", "language"]
        )
        writer.writeheader()
        writer.writerows(metadata)
    write_export_readme(session, staging / "README.md")

    try:
        rows = read_metadata(metadata_path)
        for row in rows:
            audio_path = (test_dir / row["file_name"]).resolve()
            if not audio_path.is_relative_to(test_dir.resolve()) or not audio_path.is_file():
                raise RecorderError(f"Invalid export audio path: {row['file_name']}")
        validate_hf_dataset(staging)

        if export_dir.exists():
            os.replace(export_dir, previous)
        try:
            os.replace(staging, export_dir)
        except Exception as error:
            try:
                if previous.exists() and not export_dir.exists():
                    os.replace(previous, export_dir)
            except OSError as rollback_error:
                raise RecorderError(
                    "Could not publish the new export, and rollback also failed. "
                    f"The previous export remains at {previous}: {rollback_error}"
                ) from error
            raise
        if previous.exists():
            try:
                shutil.rmtree(previous)
            except OSError as exc:
                print(
                    f"Warning: could not remove old export backup {previous}: {exc}",
                    file=sys.stderr,
                )
        return export_dir
    except Exception:
        if staging.exists():
            try:
                shutil.rmtree(staging)
            except OSError as exc:
                print(
                    f"Warning: could not remove failed export staging {staging}: {exc}",
                    file=sys.stderr,
                )
        raise


@contextmanager
def keyboard() -> Iterator[None]:
    if os.name == "nt" or not sys.stdin.isatty():
        yield
        return
    import termios
    import tty

    descriptor = sys.stdin.fileno()
    previous = termios.tcgetattr(descriptor)
    try:
        tty.setcbreak(descriptor)
        yield
    finally:
        termios.tcsetattr(descriptor, termios.TCSADRAIN, previous)


def _queue_non_tty_line(line: str) -> None:
    if line.strip() == "space":
        NON_TTY_KEYS.append(" ")
    else:
        NON_TTY_KEYS.extend(line)


def _queue_non_tty_input(text: str, *, end_of_file: bool = False) -> None:
    global NON_TTY_PARTIAL

    NON_TTY_PARTIAL += text.lower()
    while "\n" in NON_TTY_PARTIAL:
        line, NON_TTY_PARTIAL = NON_TTY_PARTIAL.split("\n", 1)
        _queue_non_tty_line(line.rstrip("\r"))
    if end_of_file and NON_TTY_PARTIAL:
        _queue_non_tty_line(NON_TTY_PARTIAL)
        NON_TTY_PARTIAL = ""
    elif NON_TTY_PARTIAL and not "space".startswith(NON_TTY_PARTIAL):
        NON_TTY_KEYS.extend(NON_TTY_PARTIAL)
        NON_TTY_PARTIAL = ""


def read_key(timeout: float = 0.1) -> str | None:
    if os.name == "nt":
        import msvcrt

        if not msvcrt.kbhit():
            time.sleep(timeout)
            return None
        return msvcrt.getwch()
    if not sys.stdin.isatty():
        if NON_TTY_KEYS:
            return NON_TTY_KEYS.popleft()
        import select

        readable, _, _ = select.select([sys.stdin], [], [], timeout)
        if not readable:
            return None
        data = os.read(sys.stdin.fileno(), 4096)
        if not data:
            _queue_non_tty_input("", end_of_file=True)
            time.sleep(timeout)
            return NON_TTY_KEYS.popleft() if NON_TTY_KEYS else None
        _queue_non_tty_input(data.decode(errors="replace"))
        return NON_TTY_KEYS.popleft() if NON_TTY_KEYS else None
    import select

    readable, _, _ = select.select([sys.stdin], [], [], timeout)
    return sys.stdin.read(1) if readable else None


def render(session: DatasetSession, status: str, duration: float = 0.0) -> None:
    os.system("cls" if os.name == "nt" else "clear")
    record = session.current
    print("=" * 72)
    print("                         ASR DATASET RECORDER")
    print("=" * 72)
    print(f"\nDataset: {session.output}")
    print(f"Progress: {session.completed_count} / {len(session.records)}")
    print("\n" + "-" * 72)
    print(f"SENTENCE {session.current_index + 1} ({record['status'].upper()})")
    print(f"\n\"{record['text']}\"\n")
    print("-" * 72)
    print("SPACE  Start / stop recording    R  Re-record    N  Skip / next")
    print("P      Previous                 Q  Quit (save progress)")
    suffix = f" ({duration:0.1f}s)" if status == "RECORDING" else ""
    print(f"\nStatus: {status}{suffix}")


def run_recorder(session: DatasetSession, device: str | None) -> None:
    capture = AudioCapture(session.sample_rate, device)
    status = "READY"
    rerecord = False
    last_render = 0.0
    try:
        with keyboard():
            while True:
                if time.monotonic() - last_render >= 0.2:
                    render(session, status, capture.duration)
                    last_render = time.monotonic()
                key = read_key(0.05)
                if key is None:
                    continue
                key = key.lower()
                if key == "q":
                    if capture.recording:
                        capture.abort()
                        print("Recording discarded. Saving progress.")
                    return
                if capture.recording:
                    if key != " ":
                        continue
                    temporary = session.audio_dir / f".{session.current['id']}.recording.wav"
                    try:
                        capture.stop(temporary)
                        session.complete_current(temporary)
                        rerecord = False
                        status = "SAVED - READY"
                    except Exception:
                        if temporary.exists():
                            temporary.unlink()
                        raise
                    continue
                if key == " ":
                    destination = session.audio_path(session.current)
                    if destination.exists() and not rerecord:
                        status = "RECORDED - PRESS R TO RE-RECORD"
                        continue
                    capture.start()
                    status = "RECORDING"
                elif key == "r":
                    rerecord = True
                    status = "RE-RECORD READY - PRESS SPACE"
                elif key == "n":
                    session.skip_current()
                    rerecord = False
                    status = "READY"
                elif key == "p":
                    session.move(-1)
                    rerecord = False
                    status = "READY"
                else:
                    continue
                last_render = 0.0
    finally:
        capture.abort()
        session.save()


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        session = DatasetSession(
            source=args.sentences.resolve(),
            output=args.output.resolve(),
            sample_rate=args.sample_rate,
            speaker_id=args.speaker_id,
            language=args.language,
        )
        if args.export_only:
            export_dir = export_dataset(session)
            print(f"\nExported and validated dataset: {export_dir}")
        else:
            run_recorder(session, args.device)
        return 0
    except (RecorderError, OSError, sd.PortAudioError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("\nInterrupted. Progress saved.", file=sys.stderr)
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
