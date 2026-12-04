"""Supervised fine-tuning for a NOVA-Scratch checkpoint.

Only assistant answer tokens contribute to loss. The held-out test set is never
read by this trainer; use evaluate_nova.py separately after training.
"""
from __future__ import annotations
import argparse, hashlib, json, math, random, time, platform
from datetime import date
from pathlib import Path
import numpy as np
import torch
from torch.nn.utils.rnn import pad_sequence
from nova_transformer import NOVATransformer, NOVATransformerConfig
from nova_tokenizer import NOVATokenizer
from nova_bpe_tokenizer import NOVABPETokenizer
from compute_engine import select_device
from runtime_telemetry import emit_event, verify_artifacts
from checkpoint_artifact_registry import register_checkpoint

def sha256(path):
    h=hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda:f.read(1024*1024),b""): h.update(chunk)
    return h.hexdigest()

def load_examples(path, tokenizer, context, require_approved=True):
    examples=[]; ids=set()
    for line_no,line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(),1):
        if not line.strip(): continue
        try: item=json.loads(line)
        except json.JSONDecodeError as e: raise ValueError(f"{path}:{line_no}: invalid JSON: {e}")
        required=("id","messages","source","license","consent","review_status")
        missing=[k for k in required if k not in item]
        if missing: raise ValueError(f"{path}:{line_no}: missing {missing}")
        if not item["id"] or item["id"] in ids: raise ValueError(f"{path}:{line_no}: blank or duplicate id")
        ids.add(item["id"])
        if item["consent"] is not True or not item["source"] or not item["license"]:
            raise ValueError(f"{path}:{line_no}: provenance/consent must be explicit")
        if require_approved and item["review_status"]!="approved":
            raise ValueError(f"{path}:{line_no}: review_status must be approved before training")
        if require_approved:
            review = item.get("human_review")
            if not isinstance(review, dict) or not isinstance(review.get("reviewer"), str) or not review["reviewer"].strip():
                raise ValueError(f"{path}:{line_no}: human_review.reviewer is required before training")
            review_date = review.get("date", review.get("reviewed_at"))
            if not isinstance(review_date, str):
                raise ValueError(f"{path}:{line_no}: human_review.date is required before training")
            try:
                date.fromisoformat(review_date)
            except ValueError as error:
                raise ValueError(f"{path}:{line_no}: human_review.date must be a valid ISO date") from error
        messages=item["messages"]
        if not isinstance(messages,list) or not messages: raise ValueError(f"{path}:{line_no}: messages must be a non-empty array")
        bos=tokenizer.token_to_id("<|bos|>")
        if bos is None: raise ValueError("Tokenizer has no BOS token")
        tokens=[bos]; labels=[-100]
        for message in messages:
            if not isinstance(message,dict) or message.get("role") not in {"system","user","assistant"}:
                raise ValueError(f"{path}:{line_no}: unsupported message role")
            content=message.get("content")
            if not isinstance(content,str) or not content.strip(): raise ValueError(f"{path}:{line_no}: empty message content")
            prefix=tokenizer.encode(f"<|{message['role']}|>\n")
            body=tokenizer.encode(content+"\n")
            tokens.extend(prefix); labels.extend([-100]*len(prefix))
            tokens.extend(body)
            labels.extend(body if message["role"]=="assistant" else [-100]*len(body))
        eos=tokenizer.token_to_id("<|eos|>")
        if eos is None: raise ValueError("Tokenizer has no EOS token")
        tokens.append(eos); labels.append(eos if any(m["role"]=="assistant" for m in messages) else -100)
        if not any(m["role"]=="user" for m in messages) or not any(m["role"]=="assistant" for m in messages):
            raise ValueError(f"{path}:{line_no}: require at least one user and assistant message")
        if len(tokens)>context: raise ValueError(f"{path}:{line_no}: {len(tokens)} tokens exceeds context {context}; shorten example or increase context")
        if sum(v!=-100 for v in labels[1:])==0: raise ValueError(f"{path}:{line_no}: no assistant targets")
        examples.append((torch.tensor(tokens,dtype=torch.long),torch.tensor(labels,dtype=torch.long),item["id"]))
    if not examples: raise ValueError(f"No approved examples found in {path}")
    return examples,ids

def collate(rows,pad_id,device):
    xs=[r[0] for r in rows]; ys=[r[1] for r in rows]
    x=pad_sequence(xs,batch_first=True,padding_value=pad_id).to(device)
    y=pad_sequence(ys,batch_first=True,padding_value=-100).to(device)
    return x,y

@torch.no_grad()
def evaluate(model,data,batch_size,pad_id,device):
    was_training=model.training
    model.eval()
    weighted_loss=0.0
    target_tokens=0
    try:
        for start in range(0,len(data),batch_size):
            x,y=collate(data[start:start+batch_size],pad_id,device)
            logits=model(x)
            targets=y[:,1:]
            loss_sum=torch.nn.functional.cross_entropy(
                logits[:,:-1,:].reshape(-1,logits.size(-1)),
                targets.reshape(-1),
                ignore_index=-100,
                reduction="sum",
            )
            count=int((targets!=-100).sum().item())
            weighted_loss+=float(loss_sum.item())
            target_tokens+=count
    finally:
        model.train(was_training)
    if target_tokens==0:
        raise ValueError("SFT validation contains no assistant target tokens")
    return weighted_loss/target_tokens

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--base-checkpoint",type=Path,required=True)
    p.add_argument("--tokenizer",type=Path,default=None)
    p.add_argument("--train",type=Path,required=True)
    p.add_argument("--validation",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--device",choices=["auto","cpu","cuda","mps"],default="auto")
    p.add_argument("--steps",type=int,default=100)
    p.add_argument("--batch-size",type=int,default=2)
    p.add_argument("--learning-rate",type=float,default=1e-4)
    p.add_argument("--eval-interval",type=int,default=20)
    p.add_argument("--seed",type=int,default=42)
    a=p.parse_args()
    if min(a.steps,a.batch_size,a.eval_interval)<=0: raise SystemExit("steps, batch-size and eval-interval must be positive")
    device=select_device(a.device)
    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
    if device.type=="cuda": torch.cuda.manual_seed_all(a.seed)
    torch.use_deterministic_algorithms(True,warn_only=True)
    state=torch.load(a.base_checkpoint,map_location="cpu",weights_only=False)
    config=NOVATransformerConfig(**state["config"])
    tok_path=a.tokenizer or (a.base_checkpoint.parent/state.get("tokenizer","tokenizer.json"))
    tokenizer_meta=json.loads(tok_path.read_text(encoding="utf-8"))
    if tokenizer_meta.get("format")=="nova-byte-bpe-v1":
        tokenizer=NOVABPETokenizer.from_file(tok_path)
        tokenizer_type="bpe"
    elif tokenizer_meta.get("format")=="nova-word-v1":
        tokenizer=NOVATokenizer.from_file(tok_path)
        tokenizer_type="word"
    else:
        raise SystemExit("Unsupported tokenizer format")
    base_tokenizer_type=state.get("training_args",{}).get("tokenizer_type", "word")
    if tokenizer_type!=base_tokenizer_type:
        raise SystemExit("Base checkpoint tokenizer metadata does not match tokenizer file")
    if tokenizer.get_vocab_size()!=config.vocab_size: raise SystemExit("Tokenizer vocabulary does not match base checkpoint")
    train,train_ids=load_examples(a.train,tokenizer,config.context_length)
    valid,val_ids=load_examples(a.validation,tokenizer,config.context_length)
    overlap=train_ids & val_ids
    if overlap: raise SystemExit(f"Train/validation ID overlap: {sorted(overlap)[:5]}")
    a.output.mkdir(parents=True,exist_ok=True)
    if any(a.output.iterdir()): raise SystemExit("Output directory must be empty; choose a new versioned run directory")
    model=NOVATransformer(config); model.load_state_dict(state["model_state_dict"]); model.to(device)
    optimizer=torch.optim.AdamW(model.parameters(),lr=a.learning_rate,weight_decay=0.01)
    pad_id=tokenizer.token_to_id("<|pad|>")
    best=math.inf; history=[]; started=time.time()
    for step in range(1,a.steps+1):
        indices=np.random.randint(0,len(train),size=a.batch_size)
        x,y=collate([train[int(i)] for i in indices],pad_id,device)
        optimizer.zero_grad(set_to_none=True)
        logits=model(x)
        loss=torch.nn.functional.cross_entropy(logits[:,:-1,:].reshape(-1,logits.size(-1)),y[:,1:].reshape(-1),ignore_index=-100)
        if not torch.isfinite(loss): raise RuntimeError(f"Non-finite training loss at step {step}")
        loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(),1.0); optimizer.step()
        if step==1 or step%a.eval_interval==0 or step==a.steps:
            val=evaluate(model,valid,a.batch_size,pad_id,device)
            improved=val<best
            if improved: best=val
            row={"step":step,"train_loss":round(float(loss.item()),6),"validation_loss":round(val,6)}
            history.append(row); print(json.dumps(row),flush=True)
            emit_event(a.output, "instruction_finetuning", "evaluation", **row)
            checkpoint={"model_state_dict":model.state_dict(),"optimizer_state_dict":optimizer.state_dict(),
                        "config":config.to_dict(),"tokenizer":"tokenizer.json","training_args":{"tokenizer_type":tokenizer_type},"step":step,
                        "best_validation_loss":best,"seed":a.seed,"base_checkpoint_sha256":sha256(a.base_checkpoint),
                        "train_sha256":sha256(a.train),"validation_sha256":sha256(a.validation)}
            torch.save(checkpoint,a.output/"last.pt")
            if improved: torch.save(checkpoint,a.output/"best.pt")
            registry_path = a.output.parent / "checkpoint-artifact-registry.jsonl"
            for checkpoint_path in (a.output / "last.pt", a.output / "best.pt"):
                if checkpoint_path.is_file():
                    registered = register_checkpoint(checkpoint_path, registry_path, a.output)
                    emit_event(a.output, "instruction_finetuning", "checkpoint_registered",
                               checkpoint=checkpoint_path.name, sha256=registered["sha256"])
            emit_event(a.output, "instruction_finetuning", "checkpoint_saved", step=step,
                       best_validation_loss=best, artifacts=verify_artifacts(a.output, ("best.pt", "last.pt")) )
    shutil_copy=__import__("shutil").copy2
    shutil_copy(tok_path,a.output/"tokenizer.json")
    manifest={"stage":"supervised_instruction_finetuning","status":"completed_research_run",
      "tokenizer":{"type":tokenizer_type,"format":tokenizer_meta.get("format")},
      "release_status":"not_approved_for_production","base_checkpoint_sha256":sha256(a.base_checkpoint),
      "train_sha256":sha256(a.train),"validation_sha256":sha256(a.validation),
      "train_examples":len(train),"validation_examples":len(valid),"train_ids":sorted(train_ids),
      "validation_ids":sorted(val_ids),"steps":a.steps,"seed":a.seed,"device":str(device),
      "training_args":{"batch_size":a.batch_size,"learning_rate":a.learning_rate,"eval_interval":a.eval_interval,"seed":a.seed},
      "torch_version":torch.__version__,"python_version":platform.python_version(),
      "best_validation_loss":best,"history":history,"elapsed_seconds":round(time.time()-started,2),
      "artifacts":verify_artifacts(a.output),
      "limitations":["Small datasets do not establish general assistant capability.",
      "The final test set is not read by this trainer.","Human review and safety evaluation remain mandatory."]}
    emit_event(a.output, "instruction_finetuning", "run_completed", step=a.steps,
               best_validation_loss=best, artifacts=manifest["artifacts"])
    (a.output/"sft_manifest.json").write_text(json.dumps(manifest,indent=2)+"\n",encoding="utf-8")
    print(f"Saved SFT checkpoint to {a.output}",flush=True)

if __name__=="__main__": main()
