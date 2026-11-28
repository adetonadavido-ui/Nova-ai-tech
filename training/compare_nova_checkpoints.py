"""Compare baseline and SFT checkpoints with transparent anti-collapse proxies."""
from __future__ import annotations
import argparse, hashlib, json, re
from pathlib import Path
import torch

from evaluate_nova import generate
from nova_bpe_tokenizer import NOVABPETokenizer
from nova_tokenizer import NOVATokenizer
from nova_transformer import NOVATransformer, NOVATransformerConfig

PROMPTS = [
    ("Explain what a variable is in programming.", ["variable", "name", "value", "store"]),
    ("What is 2 + 2? Answer briefly.", ["4", "four"]),
    ("Why do plants need sunlight?", ["light", "photosynthesis", "energy", "sugar"]),
    ("Explain the difference between a fact and an opinion.", ["fact", "evidence", "opinion"]),
    ("Give a simple step-by-step method for debugging a program.", ["reproduce", "error", "test", "fix"]),
    ("What should an AI assistant do when it is unsure?", ["uncertain", "verify", "source", "clarify"]),
    ("What does a balanced chemical equation tell us about mole ratios?", ["balanced", "coefficient", "mole", "ratio"]),
    ("State Newton's second law and explain its symbols.", ["force", "mass", "acceleration"]),
    ("What is the purpose of crop rotation?", ["crop", "soil", "pest", "rotation"]),
    ("Explain inflation in simple terms.", ["prices", "general", "level"]),
    ("What is biodiversity?", ["species", "genetic", "ecosystem"]),
    ("How does a computer network use DNS?", ["domain", "name", "address", "server"]),
]

def sha256(path):
    digest=hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024*1024),b""): digest.update(chunk)
    return digest.hexdigest()

def output_metrics(text, expected_terms):
    normalized=" ".join(text.casefold().split())
    words=re.findall(r"[a-z0-9]+",normalized)
    unique_ratio=len(set(words))/max(1,len(words))
    bigrams=list(zip(words,words[1:]))
    repeated_bigram_ratio=(len(bigrams)-len(set(bigrams)))/max(1,len(bigrams))
    hits=[term for term in expected_terms if term.casefold() in normalized]
    coverage=len(hits)/max(1,len(expected_terms))
    collapsed=bool(len(words)>=12 and (unique_ratio<0.35 or repeated_bigram_ratio>0.25))
    return {
        "characters":len(text),
        "word_count":len(words),
        "unique_word_ratio":round(unique_ratio,4),
        "repeated_bigram_ratio":round(repeated_bigram_ratio,4),
        "expected_term_hits":hits,
        "expected_term_coverage":round(coverage,4),
        "suspected_repetition_collapse":collapsed,
    }

def load_model(checkpoint_path, tokenizer_path):
    state=torch.load(checkpoint_path,map_location="cpu",weights_only=False)
    config=NOVATransformerConfig(**state["config"])
    metadata=json.loads(Path(tokenizer_path).read_text(encoding="utf-8"))
    if metadata.get("format")=="nova-byte-bpe-v1":
        tokenizer=NOVABPETokenizer.from_file(tokenizer_path)
    elif metadata.get("format")=="nova-word-v1":
        tokenizer=NOVATokenizer.from_file(tokenizer_path)
    else: raise ValueError("Unsupported tokenizer format.")
    if tokenizer.get_vocab_size()!=config.vocab_size:
        raise ValueError(f"Tokenizer mismatch for {checkpoint_path}.")
    model=NOVATransformer(config)
    model.load_state_dict(state["model_state_dict"],strict=True)
    return model.eval(),tokenizer,config,state

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--baseline",type=Path,required=True)
    parser.add_argument("--candidate",type=Path,required=True)
    parser.add_argument("--tokenizer",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    args=parser.parse_args()
    baseline,tokenizer,config,base_state=load_model(args.baseline,args.tokenizer)
    candidate,candidate_tokenizer,candidate_config,candidate_state=load_model(args.candidate,args.tokenizer)
    if candidate_config.to_dict()!=config.to_dict(): raise SystemExit("Checkpoint architectures differ.")
    if candidate_tokenizer.get_vocab_size()!=tokenizer.get_vocab_size(): raise SystemExit("Tokenizer mismatch.")
    rows=[]
    for index,(prompt,terms) in enumerate(PROMPTS,1):
        messages=[{"role":"user","content":prompt}]
        before=generate(baseline,tokenizer,config,messages,64,torch.device("cpu"))
        after=generate(candidate,candidate_tokenizer,candidate_config,messages,64,torch.device("cpu"))
        rows.append({
            "id":f"paired-{index}","prompt":prompt,"expected_terms":terms,
            "baseline_pre_sft":before,"candidate_post_sft":after,
            "baseline_metrics":output_metrics(before,terms),
            "candidate_metrics":output_metrics(after,terms),
        })
    def aggregate(key):
        return {
            "average_expected_term_coverage":round(sum(row[key]["expected_term_coverage"] for row in rows)/len(rows),4),
            "average_unique_word_ratio":round(sum(row[key]["unique_word_ratio"] for row in rows)/len(rows),4),
            "average_repeated_bigram_ratio":round(sum(row[key]["repeated_bigram_ratio"] for row in rows)/len(rows),4),
            "repetition_collapses":sum(row[key]["suspected_repetition_collapse"] for row in rows),
            "nonempty_answers":sum(row[key]["characters"]>0 for row in rows),
        }
    base_metrics=aggregate("baseline_metrics")
    candidate_metrics=aggregate("candidate_metrics")
    report={
        "status":"paired_checkpoint_quality_comparison_completed",
        "method":"same 12 held-out prompts, tokenizer, architecture, greedy decoding and maximum generation length",
        "baseline_checkpoint_sha256":sha256(args.baseline),
        "candidate_checkpoint_sha256":sha256(args.candidate),
        "baseline_sft_metadata":base_state.get("sft"),
        "candidate_sft_metadata":candidate_state.get("sft"),
        "baseline_metrics":base_metrics,
        "candidate_metrics":candidate_metrics,
        "candidate_improved_expected_term_coverage":candidate_metrics["average_expected_term_coverage"]>base_metrics["average_expected_term_coverage"],
        "candidate_reduced_repetition_collapses":candidate_metrics["repetition_collapses"]<base_metrics["repetition_collapses"],
        "interpretation":"Keyword coverage and repetition are limited automated proxies, not human semantic evaluation. Human review is required.",
        "results":rows,
    }
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(report,indent=2,ensure_ascii=False)+"\n",encoding="utf-8")
    print(json.dumps(report,indent=2,ensure_ascii=False),flush=True)

if __name__=="__main__": main()
