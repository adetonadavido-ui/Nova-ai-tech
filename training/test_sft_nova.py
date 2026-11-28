import tempfile
import unittest
from pathlib import Path

import torch

from sft_nova import encode_pair, read_pairs, load_split, validate_reviewed_dialogue_record
from pretrain_from_scratch import split_documents, load_manifest


class FakeTokenizer:
    def token_to_id(self, token):
        return {"<|bos|>": 1, "<|eos|>": 2, "<|pad|>": 0}.get(token)

    def encode(self, text):
        return [10, 11, 12]


class AssistantSpanSFTTests(unittest.TestCase):
    def test_read_pairs_extracts_multiple_dialogues(self):
        content = """# Header
<|user|>
Question one?
<|assistant|>
Answer one.

<|user|>
Question two?
<|assistant|>
Answer two.
"""
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "dialogue.md"
            path.write_text(content, encoding="utf-8")
            pairs = read_pairs([path])
        self.assertEqual(len(pairs), 2)
        self.assertEqual(pairs[0]["question"], "Question one?")
        self.assertEqual(pairs[0]["answer"], "Answer one.")

    def test_document_split_keeps_dialogue_validation_examples(self):
        files = [Path(f"doc-{i}.md") for i in range(17)]
        files[3] = Path("dialogue-train.md")
        files[11] = Path("dialogue-validation.md")
        metadata = [{"path": str(path), "data_type": "synthetic_instruction_dialogue" if path.name.startswith("dialogue-") else "reference"} for path in files]
        train_files, validation_files, _, validation_meta = split_documents(
            files, metadata, validation_fraction=0.10, seed=42
        )
        self.assertTrue(any(path.name.startswith("dialogue-") for path in validation_files))
        self.assertTrue(any(path.name.startswith("dialogue-") for path in train_files))
        self.assertEqual(len(validation_files), 2)

    def test_single_dialogue_document_stays_in_training(self):
        files = [Path("dialogue-only.md")] + [Path(f"reference-{i}.md") for i in range(19)]
        metadata = [{"path": str(path), "data_type": "synthetic_instruction_dialogue" if path.name.startswith("dialogue-") else "reference"} for path in files]
        train_files, validation_files, _, _ = split_documents(
            files, metadata, validation_fraction=0.10, seed=42
        )
        self.assertIn(Path("dialogue-only.md"), train_files)
        self.assertNotIn(Path("dialogue-only.md"), validation_files)

    def test_large_corpus_holds_out_three_dialogue_documents(self):
        files = [Path(f"doc-{i}.md") for i in range(100)]
        for i in range(83):
            files[i] = Path(f"dialogue-topic-{i}.md")
        metadata = [{"path": str(path), "data_type": "synthetic_instruction_dialogue" if path.name.startswith("dialogue-") else "reference"} for path in files]
        train_files, validation_files, _, _ = split_documents(
            files, metadata, validation_fraction=0.10, seed=42
        )
        validation_dialogues = [
            path for path in validation_files if path.name.startswith("dialogue-")
        ]
        self.assertGreaterEqual(len(validation_dialogues), 3)
        self.assertTrue(any(path.name.startswith("dialogue-") for path in train_files))

    def test_pretraining_provenance_preserves_human_review_metadata(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "dialogue.md").write_text("dialogue material", encoding="utf-8")
            (root / "reference.md").write_text("reference material", encoding="utf-8")
            metadata = {
                "source": "Original project content",
                "license": "Project-created",
                "consent": True,
                "data_type": "synthetic_instruction_dialogue",
                "review_status": "independently_human_reviewed",
                "human_reviewed": True,
                "reviewer": "Independent reviewer",
                "reviewed_at": "2026-11-28T20:00:00+00:00",
                "review_notes": "Reviewed fully.",
                "review_checks": {key: True for key in (
                    "factual_accuracy", "clarity", "nonduplication",
                    "safety", "rights_and_provenance", "training_quality"
                )},
            }
            manifest = root / "manifest.json"
            import json
            manifest.write_text(json.dumps({"documents": [
                {"path": "dialogue.md", **metadata},
                {"path": "reference.md", "source": "Reference", "license": "Project", "consent": True},
            ]}), encoding="utf-8")
            _, provenance = load_manifest(manifest, root)
            self.assertEqual(provenance[0]["review_status"], "independently_human_reviewed")
            self.assertTrue(provenance[0]["human_reviewed"])
            self.assertEqual(provenance[0]["review_checks"], metadata["review_checks"])

    def test_sft_rejects_unreviewed_synthetic_dialogue(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            path = root / "dialogue-unreviewed.md"
            path.write_text("<|user|>Q<|assistant|>A", encoding="utf-8")
            record = {
                "path": path.name,
                "data_type": "synthetic_instruction_dialogue",
                "source": "Original project material",
                "license": "Project-created",
                "consent": True,
                "review_status": "project_owner_authorized_research_use",
                "human_reviewed": False,
            }
            with self.assertRaisesRegex(ValueError, "independent human review"):
                load_split({"train": [record]}, "train", root)

    def test_sft_accepts_only_fully_approved_synthetic_dialogue(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            path = root / "dialogue-approved.md"
            path.write_text("<|user|>Q<|assistant|>A", encoding="utf-8")
            record = {
                "path": path.name,
                "data_type": "synthetic_instruction_dialogue",
                "source": "Original project material",
                "license": "Project-created",
                "consent": True,
                "review_status": "independently_human_reviewed",
                "human_reviewed": True,
                "reviewer": "Independent reviewer",
                "reviewed_at": "2026-11-28T20:00:00+00:00",
                "review_notes": "Checked factual accuracy, clarity, safety and rights.",
                "review_checks": {key: True for key in (
                    "factual_accuracy", "clarity", "nonduplication",
                    "safety", "rights_and_provenance", "training_quality"
                )},
            }
            paths = load_split({"train": [record]}, "train", root)
            self.assertEqual(paths, [path])

    def test_sft_does_not_treat_legacy_dialogue_as_synthetic_training_data(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            path = root / "dialogue-legacy.md"
            path.write_text("<|user|>Q<|assistant|>A", encoding="utf-8")
            record = {"path": path.name, "consent": True, "source": "Legacy", "license": "Project"}
            self.assertEqual(load_split({"train": [record]}, "train", root), [])

    def test_encode_pair_masks_prompt_and_trains_answer_plus_eos(self):
        inputs, targets, mask = encode_pair(
            {"question": "What is a variable?", "answer": "A named storage location."},
            FakeTokenizer(),
            context_length=16,
        )
        self.assertEqual(inputs.shape[0], 16)
        self.assertEqual(targets.shape[0], 16)
        self.assertEqual(mask.shape[0], 16)
        self.assertEqual(int(mask.sum().item()), 4)
        positions = torch.where(mask > 0)[0]
        self.assertEqual(int(targets[positions[-1]].item()), 2)
        self.assertTrue(torch.all(mask[:positions[0]] == 0).item())
        self.assertTrue(torch.all(mask[positions[-1] + 1:] == 0).item())


if __name__ == "__main__":
    unittest.main()
