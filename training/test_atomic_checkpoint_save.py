import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from pretrain_from_scratch import atomic_torch_save


class AtomicCheckpointSaveTests(unittest.TestCase):
    def test_success_replaces_destination_only_after_temp_write(self):
        with tempfile.TemporaryDirectory() as tmp:
            destination = Path(tmp) / "last.pt"
            destination.write_bytes(b"old-checkpoint")

            def fake_save(state, path):
                Path(path).write_bytes(state)

            with patch("pretrain_from_scratch.torch.save", side_effect=fake_save):
                atomic_torch_save(b"new-checkpoint", destination)

            self.assertEqual(destination.read_bytes(), b"new-checkpoint")
            self.assertEqual(list(Path(tmp).glob("last.pt.*.tmp")), [])

    def test_failed_temp_write_preserves_previous_checkpoint(self):
        with tempfile.TemporaryDirectory() as tmp:
            destination = Path(tmp) / "last.pt"
            destination.write_bytes(b"known-good-checkpoint")

            def fail_save(state, path):
                Path(path).write_bytes(b"partial")
                raise OSError("simulated interrupted write")

            with patch("pretrain_from_scratch.torch.save", side_effect=fail_save):
                with self.assertRaisesRegex(OSError, "simulated"):
                    atomic_torch_save(b"new-checkpoint", destination)

            self.assertEqual(destination.read_bytes(), b"known-good-checkpoint")
            self.assertEqual(list(Path(tmp).glob("last.pt.*.tmp")), [])


if __name__ == "__main__":
    unittest.main()
