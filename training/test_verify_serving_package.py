import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from verify_serving_package import verify

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

class ServingPackageVerificationTests(unittest.TestCase):
    def make_package(self, root):
        checkpoint = root / "best.pt"
        checkpoint.write_bytes(b"trusted-test-checkpoint")
        tokenizer = root / "tokenizer.json"
        tokenizer.write_text(json.dumps({"format": "nova-word-v1"}), encoding="utf-8")
        metadata = {
            "schema": "nova-serving-package-v1",
            "model_id": "nova-scratch-research",
            "status": "verified_research_demo_package",
            "production_approval": False,
            "activation_performed": False,
            "tokenizer_format": "nova-word-v1",
            "checkpoint": {"file": "best.pt", "sha256": digest(checkpoint),
                           "size_bytes": checkpoint.stat().st_size},
            "tokenizer": {"file": "tokenizer.json", "sha256": digest(tokenizer),
                          "size_bytes": tokenizer.stat().st_size},
        }
        (root / "serving-package.json").write_text(json.dumps(metadata), encoding="utf-8")
        return metadata

    def test_valid_package_passes(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp) / "package"
            root.mkdir()
            self.make_package(root)
            result = verify(root)
            self.assertEqual(result["status"], "verified_research_demo_package")
            self.assertFalse(result["production_approval"])
            self.assertFalse(result["activation_performed"])

    def test_modified_checkpoint_is_blocked(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp) / "package"
            root.mkdir()
            self.make_package(root)
            (root / "best.pt").write_bytes(b"modified")
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                verify(root)

    def test_wrong_checkpoint_filename_is_blocked(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp) / "package"
            root.mkdir()
            metadata = self.make_package(root)
            metadata["checkpoint"]["file"] = "../outside.pt"
            (root / "serving-package.json").write_text(json.dumps(metadata), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "filename"):
                verify(root)

    def test_production_approval_is_blocked(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp) / "package"
            root.mkdir()
            metadata = self.make_package(root)
            metadata["production_approval"] = True
            (root / "serving-package.json").write_text(json.dumps(metadata), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "production approval"):
                verify(root)

    def test_extra_file_is_blocked(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp) / "package"
            root.mkdir()
            self.make_package(root)
            (root / "unexpected.txt").write_text("extra", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Unexpected package contents"):
                verify(root)

    def test_tokenizer_format_mismatch_is_blocked(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp) / "package"
            root.mkdir()
            metadata = self.make_package(root)
            metadata["tokenizer_format"] = "nova-byte-bpe-v1"
            (root / "serving-package.json").write_text(json.dumps(metadata), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Tokenizer file format"):
                verify(root)

if __name__ == "__main__":
    unittest.main()
