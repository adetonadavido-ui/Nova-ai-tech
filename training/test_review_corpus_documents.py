import json, tempfile, unittest
from pathlib import Path
from review_corpus_documents import CHECKS, apply_reviews, build_template

class ReviewCorpusTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        # Patch the module's corpus root for isolated test files.
        import review_corpus_documents as module
        self.module = module
        self.original_root = module.ROOT
        module.ROOT = self.root
        self.addCleanup(setattr, module, "ROOT", self.original_root)
        (self.root / "dialogue.md").write_text("Original test corpus document", encoding="utf-8")
        import hashlib
        self.hash = hashlib.sha256((self.root / "dialogue.md").read_bytes()).hexdigest()
        self.manifest = {"documents":[{"path":"dialogue.md","data_type":"synthetic_instruction_dialogue","review_status":"pending_independent_human_review","human_reviewed":False}]}
    def packet(self, decision="approve", checks=None):
        return {"reviews":[{
            "path":"dialogue.md","sha256":self.hash,"decision":decision,
            "reviewer":"Independent reviewer","reviewed_at":"2026-11-28T20:00:00Z",
            "checks":checks or {key:True for key in CHECKS},"notes":"Checked against trusted references and project review rubric."
        }]}
    def test_review_template_includes_non_synthetic_corpus_documents(self):
        (self.root / "reference.md").write_text("Original reference material", encoding="utf-8")
        import hashlib
        reference_hash = hashlib.sha256((self.root / "reference.md").read_bytes()).hexdigest()
        manifest = {"documents": [
            self.manifest["documents"][0],
            {"path": "reference.md", "review_status": "project_owner_authorized_research_use", "human_reviewed": False},
        ]}
        packet = build_template(manifest)
        self.assertEqual({row["path"] for row in packet["reviews"]}, {"dialogue.md", "reference.md"})
        self.assertEqual(len(packet["reviews"]), 2)
        self.assertIn(reference_hash, {row["sha256"] for row in packet["reviews"]})

    def test_can_apply_review_to_non_synthetic_document(self):
        (self.root / "reference.md").write_text("Original reference material", encoding="utf-8")
        import hashlib
        digest = hashlib.sha256((self.root / "reference.md").read_bytes()).hexdigest()
        manifest = {"documents": [{"path": "reference.md", "review_status": "pending", "human_reviewed": False}]}
        packet = {"reviews": [{
            "path": "reference.md", "sha256": digest, "decision": "approve",
            "reviewer": "Independent reviewer", "reviewed_at": "2026-11-28T20:00:00Z",
            "checks": {key: True for key in CHECKS}, "notes": "Reviewed the complete document."
        }]}
        updated = apply_reviews(manifest, packet)
        self.assertEqual(updated["documents"][0]["review_status"], "independently_human_reviewed")

    def test_approves_only_with_all_six_checks_and_records_audit_trail(self):
        updated=apply_reviews(self.manifest, self.packet())
        item=updated["documents"][0]
        self.assertEqual(item["review_status"],"independently_human_reviewed")
        self.assertTrue(item["human_reviewed"])
        self.assertEqual(item["reviewer"],"Independent reviewer")
    def test_refuses_approval_if_any_check_fails(self):
        checks={key:True for key in CHECKS}; checks["factual_accuracy"]=False
        with self.assertRaises(ValueError): apply_reviews(self.manifest, self.packet(checks=checks))
    def test_refuses_stale_hash(self):
        packet=self.packet(); packet["reviews"][0]["sha256"]="0"*64
        with self.assertRaises(ValueError): apply_reviews(self.manifest,packet)
    def test_rejection_is_recorded_as_reviewed_but_not_approved(self):
        item=apply_reviews(self.manifest,self.packet(decision="reject"))["documents"][0]
        self.assertEqual(item["review_status"],"human_review_rejected")
        self.assertTrue(item["human_reviewed"])

if __name__=="__main__": unittest.main()
