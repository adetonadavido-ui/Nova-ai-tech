"""Audit the 100-document corpus and its synthetic dialogue training pairs."""
from __future__ import annotations
import argparse, hashlib, json, re
from pathlib import Path
from corpus_review_gate import validate_corpus_review
from corpus_text_cleaner import clean_corpus_text

ROOT = Path(__file__).resolve().parent / "corpus"
MANIFEST = ROOT / "corpus_manifest.json"
PAIR = re.compile(r"<\|user\|>\s*(.*?)\s*<\|assistant\|>\s*(.*?)(?=\s*<\|user\|>|\Z)", re.S)

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--corpus",type=Path,default=ROOT)
    parser.add_argument("--manifest",type=Path,default=MANIFEST)
    parser.add_argument("--output",type=Path,required=True)
    args=parser.parse_args()
    corpus_root=args.corpus.resolve()
    data=json.loads(args.manifest.read_text(encoding="utf-8"))
    docs=data.get("documents",[])
    if len(docs)!=100 or data.get("document_count")!=100:
        raise SystemExit(f"Expected exactly 100 manifest documents, found {len(docs)}")
    validate_corpus_review(docs)
    seen_paths=set(); seen_hashes=set(); dialogue_count=0; pair_count=0; word_count=0
    domains={}
    rows=[]
    for item in docs:
        rel=Path(item["path"])
        path=(corpus_root/rel).resolve()
        if corpus_root not in path.parents or not path.is_file():
            raise SystemExit(f"Missing or unsafe corpus path: {rel}")
        if rel.as_posix() in seen_paths: raise SystemExit(f"Duplicate path: {rel}")
        seen_paths.add(rel.as_posix())
        raw=path.read_bytes(); digest=hashlib.sha256(raw).hexdigest()
        if digest in seen_hashes: raise SystemExit(f"Duplicate document hash: {rel}")
        seen_hashes.add(digest)
        text=raw.decode("utf-8")
        cleaned_text=clean_corpus_text(text).text
        raw_words=re.findall(r"\b[\w'-]+\b",text)
        words=re.findall(r"\b[\w'-]+\b",cleaned_text)
        word_count+=len(words)
        if len(raw_words)<100: raise SystemExit(f"Document too short (<100 source words): {rel}")
        pairs=PAIR.findall(cleaned_text)
        is_new=item.get("data_type")=="synthetic_instruction_dialogue"
        if is_new:
            dialogue_count+=1
            if len(pairs) not in {4, 5}: raise SystemExit(f"Expected 4 or 5 dialogue pairs in {rel}, found {len(pairs)}")
            if any(len(q.split())<3 or len(a.split())<3 for q,a in pairs):
                raise SystemExit(f"Dialogue question or answer is empty or uninformative: {rel}")
            normalized_answers=[re.sub(r"\s+", " ", a).strip().casefold() for _,a in pairs]
            duplicate_answer_count=len(normalized_answers)-len(set(normalized_answers))
            pair_count+=len(pairs)
            domains[item.get("domain","unknown")]=domains.get(item.get("domain","unknown"),0)+1
        rows.append({"path":rel.as_posix(),"words":len(words),"dialogue_pairs":len(pairs),"duplicate_answer_count":duplicate_answer_count if is_new else 0,"sha256":digest})
    if dialogue_count!=75 or not (dialogue_count * 4 <= pair_count <= dialogue_count * 5):
        raise SystemExit(f"Expected 75 new dialogue docs with 4-5 pairs each, found {dialogue_count}/{pair_count}")
    review_counts={}
    for item in docs:
        review_counts[item.get("review_status","unknown")]=review_counts.get(item.get("review_status","unknown"),0)+1
    approved_documents=sum(1 for item in docs if item.get("human_reviewed") is True and item.get("review_status")=="independently_human_reviewed")
    approved_synthetic=sum(1 for item in docs if item.get("data_type")=="synthetic_instruction_dialogue" and item.get("human_reviewed") is True and item.get("review_status")=="independently_human_reviewed")
    report={"status":"automated_structure_passed_review_incomplete" if approved_synthetic < dialogue_count else "all_synthetic_documents_reviewed","document_count":len(docs),"new_dialogue_documents":dialogue_count,"new_dialogue_pairs":pair_count,"dialogue_pairs_per_document":{"minimum":4,"maximum":5},"documents_with_repeated_answers":sum(1 for row in rows if row["duplicate_answer_count"]>0),"repeated_answer_count":sum(row["duplicate_answer_count"] for row in rows),"approved_synthetic_documents":approved_synthetic,"approved_documents":approved_documents,"review_status_counts":review_counts,"total_words":word_count,"domains":domains,"human_review_completed":approved_documents==len(docs),"documents":rows}
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(report,indent=2,ensure_ascii=False)+"\n",encoding="utf-8")
    print(json.dumps({k:v for k,v in report.items() if k!="documents"},indent=2))
if __name__=="__main__": main()
