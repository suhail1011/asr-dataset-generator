import csv
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import soundfile as sf

import recorder


class RecorderTests(unittest.TestCase):
    def setUp(self):
        self.workspace = tempfile.TemporaryDirectory(dir=Path.cwd())
        self.root = Path(self.workspace.name)
        self.source = self.root / "sentences.txt"
        self.source.write_text(
            "First sentence.\n\n  Exact spacing.  \nThird sentence.\n",
            encoding="utf-8",
        )
        self.output = self.root / "dataset"
        self.session = recorder.DatasetSession(
            self.source, self.output, 16_000, "speaker_001", "en"
        )

    def tearDown(self):
        self.workspace.cleanup()

    def _finish_current(self):
        temporary = self.root / f".{self.session.current['id']}.test.wav"
        sf.write(
            temporary,
            np.zeros(1600, dtype=np.float32),
            16_000,
            subtype="PCM_16",
        )
        self.session.complete_current(temporary)

    def test_loads_nonempty_lines_and_preserves_text(self):
        self.assertEqual(
            [record["text"] for record in self.session.records],
            ["First sentence.", "  Exact spacing.  ", "Third sentence."],
        )

    def test_progress_resumes_and_rejects_changed_input(self):
        self._finish_current()
        resumed = recorder.DatasetSession(
            self.source, self.output, 16_000, "speaker_001", "en"
        )
        self.assertEqual(resumed.completed_count, 1)
        self.assertEqual(resumed.current_index, 1)

        self.source.write_text("Different.\n", encoding="utf-8")
        with self.assertRaisesRegex(recorder.RecorderError, "do not match"):
            recorder.DatasetSession(
                self.source, self.output, 16_000, "speaker_001", "en"
            )

    def test_refuses_nonempty_audio_without_progress(self):
        output = self.root / "orphaned"
        (output / "audio").mkdir(parents=True)
        (output / "audio" / "000001.wav").write_bytes(b"orphan")
        with self.assertRaisesRegex(recorder.RecorderError, "progress.json is missing"):
            recorder.DatasetSession(
                self.source, output, 16_000, "speaker_001", "en"
            )

    def test_export_contains_only_completed_records(self):
        self._finish_current()
        self.session.skip_current()
        self.session.move(0)
        with mock.patch.object(recorder, "validate_hf_dataset") as validate:
            destination = recorder.export_dataset(self.session)
        validate.assert_called_once()
        with (destination / "test" / "metadata.csv").open(
            encoding="utf-8", newline=""
        ) as source:
            rows = list(csv.DictReader(source))
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["file_name"], "audio/000001.wav")
        self.assertEqual(rows[0]["text"], "First sentence.")
        self.assertTrue((destination / "test" / rows[0]["file_name"]).is_file())

    def test_export_loads_as_actual_audiofolder(self):
        self._finish_current()
        export_dir = recorder.export_dataset(self.session)

        from datasets import load_dataset

        dataset = load_dataset("audiofolder", data_dir=str(export_dir))
        self.assertEqual(list(dataset), ["test"])
        self.assertEqual(dataset["test"][0]["text"], "First sentence.")
        self.assertEqual(dataset["test"][0]["audio"]["sampling_rate"], 16_000)

    def test_failed_export_replacement_preserves_previous_export(self):
        self._finish_current()
        destination = recorder.export_dataset
        with mock.patch.object(recorder, "validate_hf_dataset"):
            export_dir = destination(self.session)
        previous = export_dir / "previous.txt"
        previous.write_text("keep", encoding="utf-8")
        real_replace = recorder.os.replace

        def fail_new_export(source, target):
            if Path(source).name == ".hf_export.staging":
                raise OSError("replace failed")
            real_replace(source, target)

        with (
            mock.patch.object(recorder, "validate_hf_dataset"),
            mock.patch.object(recorder.os, "replace", side_effect=fail_new_export),
            self.assertRaisesRegex(OSError, "replace failed"),
        ):
            destination(self.session)

        self.assertEqual(previous.read_text(encoding="utf-8"), "keep")
        self.assertFalse((self.output / ".hf_export.previous").exists())
        self.assertFalse((self.output / ".hf_export.staging").exists())

    def test_export_rollback_failure_reports_previous_export_location(self):
        self._finish_current()
        with mock.patch.object(recorder, "validate_hf_dataset"):
            recorder.export_dataset(self.session)
        real_replace = recorder.os.replace

        def fail_install_and_restore(source, target):
            if Path(source).name in {".hf_export.staging", ".hf_export.previous"}:
                raise OSError("replace failed")
            real_replace(source, target)

        real_rmtree = recorder.shutil.rmtree

        def fail_staging_cleanup(path):
            if Path(path).name == ".hf_export.staging":
                raise OSError("cleanup failed")
            real_rmtree(path)

        with (
            mock.patch.object(recorder, "validate_hf_dataset"),
            mock.patch.object(
                recorder.os, "replace", side_effect=fail_install_and_restore
            ),
            mock.patch.object(
                recorder.shutil, "rmtree", side_effect=fail_staging_cleanup
            ),
            mock.patch.object(recorder.sys, "stderr"),
            self.assertRaisesRegex(
                recorder.RecorderError, r"previous export remains at .*\.hf_export\.previous"
            ),
        ):
            recorder.export_dataset(self.session)

        self.assertTrue((self.output / ".hf_export.previous").is_dir())
        self.assertTrue((self.output / ".hf_export.staging").is_dir())

    def test_export_cleanup_failure_does_not_fail_published_export(self):
        self._finish_current()
        with mock.patch.object(recorder, "validate_hf_dataset"):
            recorder.export_dataset(self.session)
        real_rmtree = recorder.shutil.rmtree

        def fail_previous_cleanup(path):
            if Path(path).name == ".hf_export.previous":
                raise OSError("cleanup failed")
            real_rmtree(path)

        with (
            mock.patch.object(recorder, "validate_hf_dataset"),
            mock.patch.object(
                recorder.shutil, "rmtree", side_effect=fail_previous_cleanup
            ),
            mock.patch.object(recorder.sys, "stderr"),
        ):
            export_dir = recorder.export_dataset(self.session)

        self.assertTrue((export_dir / "test" / "metadata.csv").is_file())

    def test_validation_rejects_invalid_wav(self):
        path = self.output / "audio" / "bad.wav"
        sf.write(path, np.zeros(100, dtype=np.float32), 8_000, subtype="PCM_16")
        with self.assertRaisesRegex(recorder.RecorderError, "sample rate"):
            recorder.validate_audio_file(path, 16_000)

    def test_non_tty_keyboard_read_does_not_block_without_input(self):
        read_fd, write_fd = os.pipe()
        recorder.NON_TTY_KEYS.clear()
        recorder.NON_TTY_PARTIAL = ""
        try:
            with os.fdopen(read_fd, "r", encoding="utf-8") as stdin:
                with mock.patch.object(recorder.sys, "stdin", stdin):
                    self.assertIsNone(recorder.read_key(0.01))
                    os.write(write_fd, b"r \nspace\nn\n")
                    self.assertEqual(recorder.read_key(0.01), "r")
                    self.assertEqual(recorder.read_key(0.01), " ")
                    self.assertEqual(recorder.read_key(0.01), " ")
                    self.assertEqual(recorder.read_key(0.01), "n")
        finally:
            os.close(write_fd)
            recorder.NON_TTY_KEYS.clear()
            recorder.NON_TTY_PARTIAL = ""

    def test_audio_backend_error_prevents_recording_completion(self):
        capture = recorder.AudioCapture(16_000, None)
        capture._stream = mock.Mock()
        capture._chunks.append(np.zeros(100, dtype=np.float32))
        capture._errors.append("input overflow")
        destination = self.output / "audio" / "000001.wav"

        with self.assertRaisesRegex(recorder.RecorderError, "input overflow"):
            capture.stop(destination)

        self.assertFalse(destination.exists())
        self.assertIsNone(capture._stream)

    def test_audio_capture_writes_exact_requested_staging_path(self):
        capture = recorder.AudioCapture(16_000, None)
        capture._stream = mock.Mock()
        capture._chunks.append(np.zeros(160, dtype=np.float32))
        destination = self.session.audio_dir / ".000001.recording.wav"

        capture.stop(destination)

        self.assertTrue(destination.is_file())
        self.assertFalse(
            (
                self.session.audio_dir / ".000001.recording.recording.wav"
            ).exists()
        )
        recorder.validate_audio_file(destination, 16_000)

    def test_skip_preserves_an_existing_completed_recording(self):
        self._finish_current()
        self.session.move(-1)
        self.session.skip_current()
        self.assertEqual(self.session.records[0]["status"], recorder.STATUS_COMPLETED)
        self.assertTrue(self.session.audio_path(self.session.records[0]).is_file())

    def test_progress_save_failure_preserves_previous_recording(self):
        self._finish_current()
        self.session.move(-1)
        destination = self.session.audio_path(self.session.current)
        previous = destination.read_bytes()
        replacement = self.root / ".replacement.wav"
        sf.write(
            replacement,
            np.ones(800, dtype=np.float32),
            16_000,
            subtype="PCM_16",
        )

        with (
            mock.patch.object(self.session, "save", side_effect=OSError("save failed")),
            self.assertRaisesRegex(OSError, "save failed"),
        ):
            self.session.complete_current(replacement)

        self.assertEqual(destination.read_bytes(), previous)
        self.assertEqual(self.session.current["status"], recorder.STATUS_COMPLETED)
        self.assertEqual(self.session.current_index, 0)

    def test_progress_rollback_failure_reports_backup_location(self):
        self._finish_current()
        self.session.move(-1)
        replacement = self.root / ".replacement.wav"
        sf.write(
            replacement,
            np.ones(800, dtype=np.float32),
            16_000,
            subtype="PCM_16",
        )
        real_replace = recorder.os.replace

        def fail_restore(source, target):
            if Path(source).name.endswith(".backup"):
                raise OSError("restore failed")
            real_replace(source, target)

        with (
            mock.patch.object(self.session, "save", side_effect=OSError("save failed")),
            mock.patch.object(recorder.os, "replace", side_effect=fail_restore),
            self.assertRaisesRegex(recorder.RecorderError, "Audio data remains at"),
        ):
            self.session.complete_current(replacement)

        backups = list(self.session.audio_dir.glob(".*.backup"))
        self.assertEqual(len(backups), 1)

    def test_recording_backup_cleanup_failure_keeps_completed_replacement(self):
        self._finish_current()
        self.session.move(-1)
        replacement = self.root / ".replacement.wav"
        sf.write(
            replacement,
            np.ones(800, dtype=np.float32),
            16_000,
            subtype="PCM_16",
        )
        with (
            mock.patch.object(Path, "unlink", side_effect=OSError("cleanup failed")),
            mock.patch.object(recorder.sys, "stderr"),
        ):
            self.session.complete_current(replacement)

        self.assertEqual(self.session.records[0]["status"], recorder.STATUS_COMPLETED)
        self.assertEqual(self.session.current_index, 1)
        self.assertEqual(
            sf.info(self.session.audio_path(self.session.records[0])).frames, 800
        )

    def test_main_exports_only_when_export_only_requested(self):
        with (
            mock.patch.object(recorder, "DatasetSession") as session_class,
            mock.patch.object(recorder, "run_recorder") as run,
            mock.patch.object(recorder, "export_dataset", return_value=self.output / "hf_export") as export,
        ):
            exit_code = recorder.main([str(self.source), "--output", str(self.output)])
            run.assert_called_once()
            export.assert_not_called()
            self.assertEqual(exit_code, 0)

        with (
            mock.patch.object(recorder, "DatasetSession") as session_class,
            mock.patch.object(recorder, "run_recorder") as run,
            mock.patch.object(recorder, "export_dataset", return_value=self.output / "hf_export") as export,
        ):
            exit_code = recorder.main(
                [str(self.source), "--output", str(self.output), "--export-only"]
            )
            run.assert_not_called()
            export.assert_called_once_with(session_class.return_value)
            self.assertEqual(exit_code, 0)

    def test_main_reports_filesystem_errors_without_traceback(self):
        with (
            mock.patch.object(recorder, "DatasetSession"),
            mock.patch.object(
                recorder, "export_dataset", side_effect=OSError("disk unavailable")
            ),
            mock.patch.object(recorder.sys, "stderr"),
        ):
            exit_code = recorder.main(
                [str(self.source), "--output", str(self.output), "--export-only"]
            )

        self.assertEqual(exit_code, 1)


if __name__ == "__main__":
    unittest.main()
