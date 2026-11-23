import csv
import json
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

    def test_validation_rejects_invalid_wav(self):
        path = self.output / "audio" / "bad.wav"
        sf.write(path, np.zeros(100, dtype=np.float32), 8_000, subtype="PCM_16")
        with self.assertRaisesRegex(recorder.RecorderError, "sample rate"):
            recorder.validate_audio_file(path, 16_000)

    def test_skip_preserves_an_existing_completed_recording(self):
        self._finish_current()
        self.session.move(-1)
        self.session.skip_current()
        self.assertEqual(self.session.records[0]["status"], recorder.STATUS_COMPLETED)
        self.assertTrue(self.session.audio_path(self.session.records[0]).is_file())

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


if __name__ == "__main__":
    unittest.main()
