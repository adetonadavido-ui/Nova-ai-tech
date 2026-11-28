"""Validate NOVA SFT JSONL datasets and emit reproducibility hashes."""
import argparse,hashlib,json
from pathlib import Path

def main():
 p=argparse.ArgumentParser()
 p.add_argument("--train",required=True); p.add_argument("--validation",required=True); p.add_argument("--test",required=True)
 p.add_argument("--output",default="sft_dataset_manifest.json")
 a=p.parse_args(); sets={}; all_ids={}
 for split,path in (("train",a.train),("validation",a.validation),("test",a.test)):
  ids=set(); count=0
  for n,line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(),1):
   if not line.strip(): continue
   obj=json.loads(line); eid=obj.get("id")
   if not eid or eid in ids: raise SystemExit(f"{split}:{n}: missing/duplicate id")
   ids.add(eid); count+=1
   if obj.get("consent") is not True or not obj.get("source") or not obj.get("license"):
    raise SystemExit(f"{split}:{n}: missing provenance/consent")
   if obj.get("review_status")!="approved": raise SystemExit(f"{split}:{n}: record not approved")
   msgs=obj.get("messages")
   if not isinstance(msgs,list) or not msgs: raise SystemExit(f"{split}:{n}: messages missing")
   if split=="test":
    if any(m.get("role")=="assistant" for m in msgs): raise SystemExit(f"{split}:{n}: test messages must be prompt-only")
    if "expected_contains" not in obj: raise SystemExit(f"{split}:{n}: expected_contains required")
   else:
    roles=[m.get("role") for m in msgs]
    if "user" not in roles or "assistant" not in roles: raise SystemExit(f"{split}:{n}: needs user and assistant turns")
  digest=hashlib.sha256(Path(path).read_bytes()).hexdigest()
  sets[split]={"path":str(path),"examples":count,"sha256":digest}; all_ids[split]=ids
 for x,y in (("train","validation"),("train","test"),("validation","test")):
  overlap=all_ids[x]&all_ids[y]
  if overlap: raise SystemExit(f"ID overlap between {x} and {y}: {sorted(overlap)[:5]}")
 result={"schema_version":"1.0","dataset_status":"validated_structure_and_split_ids",
         "human_review_still_required":True,"splits":sets,
         "note":"Structural validation does not establish factual correctness, rights, safety, or semantic deduplication."}
 Path(a.output).write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
 print(json.dumps(result,indent=2))
if __name__=="__main__": main()
