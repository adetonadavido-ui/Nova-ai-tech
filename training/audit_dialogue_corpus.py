"""Audit the 100-document corpus and its synthetic dialogue training pairs."""
from __future__ import annotations
import argparse, hashlib, json, re
from pathlib import Path

ROOT = Path(__file__).resolve().parent / "corpus"
MANIFEST = ROOT / "corpus_manifest.json"
PAIR = re.compile(r"<\|user\|>\s*(.*?)\s*<\|assistant\|>\s*(.*?)(?=\s*<\|user\|>|\Z)", re.S)

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--output",type=Path,required=True)
    args=parser.parse_args()
    data=json.loads(MANIFEST.read_text(encoding="utf-8"))
    docs=data.get("documents",[])
    if len(docs)!=100 or data.get("document_count")!=100:
        raise SystemExit(f"Expected exactly 100 manifest documents, found {len(docs)}")
    seen_paths=set(); seen_hashes=set(); dialogue_count=0; pair_count=0; word_count=0
    domains={}
    rows=[]
    for item in docs:
        rel=Path(item["path"])
        path=(ROOT/rel).resolve()
        if ROOT.resolve() not in path.parents or not path.is_file():
            raise SystemExit(f"Missing or unsafe corpus path: {rel}")
        if rel.as_posix() in seen_paths: raise SystemExit(f"Duplicate path: {rel}")
        seen_paths.add(rel.as_posix())
        raw=path.read_bytes(); digest=hashlib.sha256(raw).hexdigest()
        if digest in seen_hashes: raise SystemExit(f"Duplicate document hash: {rel}")
        seen_hashes.add(digest)
        text=raw.decode("utf-8")
        words=re.findall(r"\b[\w'-]+\b",text)
        word_count+=len(words)
        if len(words)<100: raise SystemExit(f"Document too short (<100 words): {rel}")
        pairs=PAIR.findall(text)
        is_new=item.get("data_type")=="synthetic_instruction_dialogue"
        status = item.get("review_status")
        if is_new:
            allowed_statuses = {
                "pending_independent_human_review": False,
                "independently_human_reviewed": True,
                "human_review_rejected": True,
                "human_review_revision_required": True,
            }
            if status not in allowed_statuses or item.get("human_reviewed") is not allowed_statuses[status]:
                raise SystemExit(f"Invalid human-review record for {rel}")
            if status == "independently_human_reviewed":
                if not item.get("reviewer") or not item.get("reviewed_at") or not item.get("review_notes"):
                    raise SystemExit(f"Approved document lacks reviewer audit trail: {rel}")
                if not all(item.get("review_checks", {}).values()) or len(item.get("review_checks", {})) != 6:
                    raise SystemExit(f"Approved document lacks six passing review checks: {rel}")
        elif status != "project_owner_authorized_research_use" or item.get("human_reviewed") is not False:
            raise SystemExit(f"Unexpected status for original project document: {rel}")
        if is_new:
            dialogue_count+=1
            if len(pairs)!=5: raise SystemExit(f"Expected 5 dialogue pairs in {rel}, found {len(pairs)}")
            if any(len(q.split())<3 or len(a.split())<12 for q,a in pairs):
                raise SystemExit(f"Dialogue question or answer too short: {rel}")
            if len({a.strip() for _,a in pairs})!=5:
                raise SystemExit(f"Duplicate answers in {rel}")
            pair_count+=len(pairs)
            domains[item.get("domain","unknown")]=domains.get(item.get("domain","unknown"),0)+1
        rows.append({"path":rel.as_posix(),"words":len(words),"dialogue_pairs":len(pairs),"sha256":digest})
    if dialogue_count!=75 or pair_count!=375:
        raise SystemExit(f"Expected 75 new dialogue docs / 375 pairs, found {dialogue_count}/{pair_count}")
    review_counts={}
    for item in docs:
        review_counts[item.get("review_status","unknown")]=review_counts.get(item.get("review_status","unknown"),0)+1
    approved=sum(1 for item in docs if item.get("review_status")=="independently_human_reviewed")
    report={"status":"automated_structure_passed_human_review_pending" if approved < dialogue_count else "all_synthetic_documents_independently_reviewed","document_count":len(docs),"new_dialogue_documents":dialogue_count,"new_dialogue_pairs":pair_count,"approved_synthetic_documents":approved,"review_status_counts":review_counts,"total_words":word_count,"domains":domains,"human_review_completed":approved==dialogue_count,"documents":rows}
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(report,indent=2,ensure_ascii=False)+"\n",encoding="utf-8")
    print(json.dumps({k:v for k,v in report.items() if k!="documents"},indent=2))
if __name__=="__main__": main()
