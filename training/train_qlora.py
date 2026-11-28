"""Run supervised QLoRA fine-tuning for NOVA on a CUDA Linux GPU.

This creates a PEFT adapter checkpoint; it does not retrain all base-model weights.
Use only reviewed, licensed, consented data produced by training_lab.py.
"""
import argparse
import json
from pathlib import Path


def read_jsonl(path: Path) -> list[dict]:
    rows = []
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        row = json.loads(line)
        messages = row.get("messages") if isinstance(row, dict) else None
        if not isinstance(messages, list) or len(messages) < 2:
            raise ValueError(f"Invalid chat example at {path}:{line_number}")
        if messages[0].get("role") != "user" or messages[-1].get("role") != "assistant":
            raise ValueError(f"Expected user-to-assistant conversation at {path}:{line_number}")
        if any(not isinstance(m.get("content"), str) or not m["content"].strip() for m in messages):
            raise ValueError(f"Empty or invalid message at {path}:{line_number}")
        rows.append({"messages": messages})
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Fine-tune a NOVA Qwen model with 4-bit QLoRA.")
    parser.add_argument("--train", type=Path, default=Path("training/output/train.jsonl"))
    parser.add_argument("--validation", type=Path, default=Path("training/output/validation.jsonl"))
    parser.add_argument("--output", type=Path, default=Path("local-checkpoints/nova-qwen3-4b-lora-v1"))
    parser.add_argument("--model", default="Qwen/Qwen3-4B-Instruct-2507")
    parser.add_argument("--max-length", type=int, default=2048)
    parser.add_argument("--epochs", type=float, default=2.0)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--min-train-examples", type=int, default=100)
    parser.add_argument("--min-validation-examples", type=int, default=10)
    parser.add_argument("--allow-small-dataset", action="store_true",
                        help="Allow a tiny experiment; not suitable for a production model.")
    args = parser.parse_args()

    if args.max_length < 256 or args.max_length > 8192:
        raise SystemExit("--max-length must be between 256 and 8192.")
    if not 0 < args.epochs <= 10:
        raise SystemExit("--epochs must be greater than 0 and no more than 10.")
    if not 1e-6 <= args.learning_rate <= 5e-4:
        raise SystemExit("--learning-rate must be between 0.000001 and 0.0005.")
    if args.output.exists() and any(args.output.iterdir()):
        raise SystemExit("Output directory already contains files. Choose a new versioned output path.")

    train_rows = read_jsonl(args.train)
    validation_rows = read_jsonl(args.validation)
    if not args.allow_small_dataset and (
        len(train_rows) < args.min_train_examples or len(validation_rows) < args.min_validation_examples
    ):
        raise SystemExit(
            f"Dataset too small: found {len(train_rows)} train and {len(validation_rows)} validation examples. "
            f"Need at least {args.min_train_examples} train and {args.min_validation_examples} validation examples. "
            "Review and expand your licensed dataset; do not lower this safeguard just to force a run."
        )

    try:
        import torch
        from datasets import Dataset
        from peft import LoraConfig
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
        from trl import SFTConfig, SFTTrainer
    except ImportError as exc:
        raise SystemExit(
            "GPU training dependencies are missing. Install training/requirements-gpu.txt "
            "in a compatible Linux CUDA environment."
        ) from exc

    if not torch.cuda.is_available():
        raise SystemExit(
            "No CUDA GPU is available. This QLoRA runner requires a supported NVIDIA GPU; "
            "it will not silently fall back to a phone or CPU."
        )

    compute_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    quantization = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=compute_dtype,
    )

    print(f"Loading base model {args.model}; no base weights will be overwritten.")
    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=False)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        quantization_config=quantization,
        device_map="auto",
        torch_dtype=compute_dtype,
        trust_remote_code=False,
    )
    model.config.use_cache = False

    train_dataset = Dataset.from_list(train_rows)
    validation_dataset = Dataset.from_list(validation_rows)
    args.output.mkdir(parents=True, exist_ok=True)

    training_args = SFTConfig(
        output_dir=str(args.output / "trainer_state"),
        num_train_epochs=args.epochs,
        learning_rate=args.learning_rate,
        per_device_train_batch_size=1,
        per_device_eval_batch_size=1,
        gradient_accumulation_steps=8,
        gradient_checkpointing=True,
        logging_steps=10,
        eval_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=2,
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        bf16=(compute_dtype == torch.bfloat16),
        fp16=(compute_dtype == torch.float16),
        optim="paged_adamw_8bit",
        max_length=args.max_length,
        assistant_only_loss=True,
        packing=False,
        report_to="none",
        seed=42,
    )
    adapter_config = LoraConfig(
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )
    trainer = SFTTrainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=validation_dataset,
        processing_class=tokenizer,
        peft_config=adapter_config,
    )
    trainer.train()
    trainer.save_model(str(args.output))
    tokenizer.save_pretrained(str(args.output))
    summary = {
        "base_model": args.model,
        "method": "QLoRA 4-bit NF4 + LoRA adapter",
        "train_examples": len(train_rows),
        "validation_examples": len(validation_rows),
        "epochs": args.epochs,
        "max_length": args.max_length,
        "learning_rate": args.learning_rate,
        "adapter_checkpoint": str(args.output),
        "trained_at_utc": __import__("datetime").datetime.now(__import__("datetime").timezone.utc).isoformat(),
        "warning": "Adapter checkpoint requires the exact base model at inference. Review evaluation and safety before promotion.",
    }
    (args.output / "nova-training-manifest.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(f"Adapter saved to {args.output}")
    print("Base model weights were not overwritten. Evaluate and human-review before promotion.")


if __name__ == "__main__":
    main()
