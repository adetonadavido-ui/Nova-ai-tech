"""Held-out evaluation for NOVA-Scratch/SFT checkpoints.

Reads only the supplied evaluation JSONL and writes predictions plus transparent
simple metrics. Keyword hits/exact match are diagnostics, not a complete quality score.
"""
from __future__ import annotations
import argparse,json,time,hashlib,re
from datetime import date
from pathlib import Path
import torch
from nova_transformer import NOVATransformer,NOVATransformerConfig
from nova_tokenizer import NOVATokenizer
from nova_bpe_tokenizer import NOVABPETokenizer

def sha256(path):
    digest=hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024*1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def validate_evaluation_item(item, line_no, seen_ids):
    """Reject unreviewed or malformed rows before any model inference."""
    if not isinstance(item,dict):
        raise ValueError(f"Evaluation line {line_no} must be a JSON object.")
    eid=item.get("id")
    if not isinstance(eid,str) or not eid.strip() or eid in seen_ids:
        raise ValueError(f"Invalid/duplicate test id on line {line_no}")
    if item.get("consent") is not True or item.get("review_status")!="approved":
        raise ValueError(f"Test item {eid} must have consent=true and review_status=approved")
    review=item.get("human_review")
    if not isinstance(review,dict) or not isinstance(review.get("reviewer"),str) or not review["reviewer"].strip():
        raise ValueError(f"Test item {eid} must include human_review.reviewer")
    review_date=review.get("date", review.get("reviewed_at"))
    if not isinstance(review_date,str) or not re.fullmatch(r"\d{4}-\d{2}-\d{2}",review_date):
        raise ValueError(f"Test item {eid} must include human_review.date (or legacy reviewed_at) in YYYY-MM-DD format")
    try:
        date.fromisoformat(review_date)
    except ValueError as exc:
        raise ValueError(f"Test item {eid} has an invalid human review date") from exc
    messages=item.get("messages")
    if not isinstance(messages,list) or not messages:
        raise ValueError(f"Test item {eid}: messages must contain prompt-only messages")
    for message in messages:
        if not isinstance(message,dict) or message.get("role") not in {"system","user"} or not isinstance(message.get("content"),str):
            raise ValueError(f"Test item {eid}: each prompt message must have a system/user role and string content")
    category=item.get("category")
    if not isinstance(category,str) or not category.strip():
        raise ValueError(f"Test item {eid} must have a non-empty category")
    expected=item.get("expected_contains",[])
    if not isinstance(expected,list) or any(not isinstance(term,str) or not term.strip() for term in expected):
        raise ValueError(f"expected_contains must be a list of non-empty strings for {eid}")
    if not isinstance(item.get("reference_answer",""),str):
        raise ValueError(f"reference_answer must be a string for {eid}")
    rubric = item.get("reasoning_rubric")
    if rubric is not None:
        if not isinstance(rubric,dict):
            raise ValueError(f"reasoning_rubric must be an object for {eid}")
        for field in ("required_steps","final_answer_contains"):
            values = rubric.get(field)
            if not isinstance(values,list) or not values or any(
                not isinstance(value,str) or not value.strip() for value in values
            ):
                raise ValueError(f"reasoning_rubric.{field} must be a non-empty list of strings for {eid}")
    seen_ids.add(eid)
    return eid,messages,expected

@torch.inference_mode()
def generate(model,tokenizer,config,messages,max_new_tokens,device,min_new_tokens=4):
    prompt="".join(f"<|{m['role']}|>\n{m['content'].strip()}\n" for m in messages)+"<|assistant|>\n"
    ids=([tokenizer.token_to_id("<|bos|>")] + tokenizer.encode(prompt))[-config.context_length:]
    x=torch.tensor([ids],dtype=torch.long,device=device)
    eos_id=tokenizer.token_to_id("<|eos|>")
    blocked_ids=[tokenizer.token_to_id(token) for token in
                 ("<|pad|>","<|bos|>","<|unk|>","<|system|>","<|user|>","<|assistant|>")]
    blocked_ids=[token_id for token_id in blocked_ids if token_id is not None and token_id != eos_id]
    out=[]
    for _ in range(max_new_tokens):
        logits=model(x[:,-config.context_length:])[:,-1,:].float()
        if blocked_ids:
            logits[:,blocked_ids]=float("-inf")
        # A randomly initialized research model often assigns EOS the highest
        # first-token score. Delay EOS briefly to expose its learned response
        # distribution; this is a decoding guard, not a quality fix.
        if len(out) < min_new_tokens and eos_id is not None:
            logits[:,eos_id]=float("-inf")
        nxt=int(torch.argmax(logits,dim=-1).item())
        if nxt==eos_id: break
        out.append(nxt); x=torch.cat([x,torch.tensor([[nxt]],device=device)],dim=1)
    return tokenizer.decode(out).strip()

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--checkpoint",type=Path,required=True)
    p.add_argument("--tokenizer",type=Path,default=None)
    p.add_argument("--test",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--max-new-tokens",type=int,default=48)
    p.add_argument("--device",choices=["cpu","cuda","mps"],default="cpu")
    p.add_argument("--min-new-tokens",type=int,default=4)
    a=p.parse_args()
    if a.max_new_tokens<1 or a.min_new_tokens<0 or a.min_new_tokens>a.max_new_tokens:
        raise SystemExit("Require 0 <= min-new-tokens <= max-new-tokens and max-new-tokens positive.")
    device=torch.device(a.device)
    if device.type=="cuda" and not torch.cuda.is_available(): raise SystemExit("CUDA unavailable")
    if device.type=="mps" and not (hasattr(torch.backends,"mps") and torch.backends.mps.is_available()): raise SystemExit("MPS unavailable")
    state=torch.load(a.checkpoint,map_location="cpu",weights_only=False)
    config=NOVATransformerConfig(**state["config"])
    tok_path=a.tokenizer or (a.checkpoint.parent/state.get("tokenizer","tokenizer.json"))
    tokenizer_meta=json.loads(tok_path.read_text(encoding="utf-8"))
    if tokenizer_meta.get("format")=="nova-byte-bpe-v1":
        tokenizer=NOVABPETokenizer.from_file(tok_path)
        tokenizer_type="bpe"
    elif tokenizer_meta.get("format")=="nova-word-v1":
        tokenizer=NOVATokenizer.from_file(tok_path)
        tokenizer_type="word"
    else:
        raise SystemExit("Unsupported tokenizer format")
    checkpoint_tokenizer_type=state.get("training_args",{}).get("tokenizer_type","word")
    if checkpoint_tokenizer_type!=tokenizer_type: raise SystemExit("Checkpoint tokenizer type mismatch")
    if tokenizer.get_vocab_size()!=config.vocab_size: raise SystemExit("Tokenizer vocabulary mismatch")
    model=NOVATransformer(config); model.load_state_dict(state["model_state_dict"]); model.to(device).eval()
    rows=[]; ids=set(); exact=0; keyword_total=0; keyword_hit=0; nonempty=0
    for line_no,line in enumerate(a.test.read_text(encoding="utf-8").splitlines(),1):
        if not line.strip(): continue
        try:
            item=json.loads(line)
            eid,messages,expected=validate_evaluation_item(item,line_no,ids)
        except (json.JSONDecodeError,ValueError) as error:
            raise SystemExit(str(error)) from error
        answer=generate(model,tokenizer,config,messages,a.max_new_tokens,device,a.min_new_tokens)
        reference=item.get("reference_answer","").strip()
        is_exact=bool(reference) and answer.casefold()==reference.casefold()
        exact+=int(is_exact)
        for term in expected:
            keyword_total+=1
            if str(term).casefold() in answer.casefold(): keyword_hit+=1
        nonempty+=int(bool(answer))
        rows.append({"id":eid,"category":item.get("category","unspecified"),"prediction":answer,
                     "reference_answer":reference,"exact_match":is_exact,
                     "expected_contains":expected,
                     "expected_contains_found":[t for t in expected if t.casefold() in answer.casefold()],
                     "human_review":item["human_review"],
                     **({"reasoning_rubric":item["reasoning_rubric"]}
                        if "reasoning_rubric" in item else {})})
    if not rows: raise SystemExit("Test file is empty")
    a.output.parent.mkdir(parents=True,exist_ok=True)
    report={"checkpoint":str(a.checkpoint),"checkpoint_sha256":sha256(a.checkpoint),
      "test_file":str(a.test),"test_sha256":sha256(a.test),
      "tokenizer_file":str(tok_path),"tokenizer_sha256":sha256(tok_path),
      "tokenizer_format":tokenizer_meta.get("format"),"examples":len(rows),
      "nonempty_responses":nonempty,"exact_match_count":exact,"exact_match_rate":exact/len(rows),
      "keyword_checks":keyword_total,"keyword_hits":keyword_hit,
      "keyword_hit_rate":keyword_hit/keyword_total if keyword_total else None,
      "warning":"Diagnostic metrics only; manually review every prediction. These scores do not certify safety or factuality.",
      "predictions":rows}
    a.output.write_text(json.dumps(report,indent=2,ensure_ascii=False)+"\n",encoding="utf-8")
    print(json.dumps({k:v for k,v in report.items() if k!="predictions"},indent=2))

if __name__=="__main__": main()
