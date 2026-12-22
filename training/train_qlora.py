"""QLoRA con transformers + peft (sin TRL, para evitar cambios de API).
Uso: python training/train_qlora.py --data data/datasets/train_D.jsonl --out /content/drive/MyDrive/rla/adapter_D"""
import argparse, json
from pathlib import Path

import torch
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from torch.utils.data import Dataset
from transformers import (AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, Trainer, TrainingArguments)

ap = argparse.ArgumentParser()
ap.add_argument("--data", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--model", default="Qwen/Qwen2.5-7B-Instruct")
ap.add_argument("--epochs", type=float, default=2)
ap.add_argument("--max-len", type=int, default=2048)
ap.add_argument("--lr", type=float, default=2e-4)
ap.add_argument("--grad-accum", type=int, default=16)
args = ap.parse_args()

tok = AutoTokenizer.from_pretrained(args.model)
if tok.pad_token is None:
    tok.pad_token = tok.eos_token


class SFTData(Dataset):
    """Pérdida solo sobre la respuesta del asistente. Descarta (no trunca) ejemplos demasiado largos."""
    def __init__(self, path):
        self.rows, dropped = [], 0
        for line in open(path, encoding="utf-8"):
            msgs = json.loads(line)["messages"]
            prompt = tok.apply_chat_template(msgs[:-1], tokenize=False, add_generation_prompt=True)
            full = tok.apply_chat_template(msgs, tokenize=False)
            p_ids = tok(prompt, add_special_tokens=False)["input_ids"]
            f_ids = tok(full, add_special_tokens=False)["input_ids"]
            if len(f_ids) > args.max_len:
                dropped += 1; continue
            self.rows.append({"input_ids": f_ids, "labels": [-100] * len(p_ids) + f_ids[len(p_ids):]})
        print(f"{len(self.rows)} ejemplos ({dropped} descartados por longitud)")

    def __len__(self): return len(self.rows)
    def __getitem__(self, i): return self.rows[i]


def collate(batch):
    n = max(len(b["input_ids"]) for b in batch)
    ids = torch.full((len(batch), n), tok.pad_token_id); lab = torch.full((len(batch), n), -100); att = torch.zeros((len(batch), n), dtype=torch.long)
    for i, b in enumerate(batch):
        L = len(b["input_ids"])
        ids[i, :L] = torch.tensor(b["input_ids"]); lab[i, :L] = torch.tensor(b["labels"]); att[i, :L] = 1
    return {"input_ids": ids, "labels": lab, "attention_mask": att}


use_bf16 = torch.cuda.get_device_capability()[0] >= 8  # T4 -> fp16
dtype = torch.bfloat16 if use_bf16 else torch.float16
model = AutoModelForCausalLM.from_pretrained(
    args.model, device_map={"": 0}, torch_dtype=dtype,
    quantization_config=BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=dtype),
)
model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
model = get_peft_model(model, LoraConfig(
    r=16, lora_alpha=32, lora_dropout=0.05, task_type="CAUSAL_LM",
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]))
model.print_trainable_parameters()

out = Path(args.out)
targs = TrainingArguments(
    output_dir=str(out / "checkpoints"), per_device_train_batch_size=1, gradient_accumulation_steps=args.grad_accum,
    num_train_epochs=args.epochs, learning_rate=args.lr, lr_scheduler_type="cosine", warmup_ratio=0.03,
    logging_steps=10, save_strategy="epoch", save_total_limit=2, optim="paged_adamw_8bit",
    fp16=not use_bf16, bf16=use_bf16, gradient_checkpointing=True, gradient_checkpointing_kwargs={"use_reentrant": False},
    report_to="none", remove_unused_columns=False)
trainer = Trainer(model=model, args=targs, train_dataset=SFTData(args.data), data_collator=collate)
ckpts = sorted((out / "checkpoints").glob("checkpoint-*")) if (out / "checkpoints").exists() else []
trainer.train(resume_from_checkpoint=str(ckpts[-1]) if ckpts else None)
model.save_pretrained(out); tok.save_pretrained(out)
print("Adaptador guardado en", out)
