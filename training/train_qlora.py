"""Entrenamiento QLoRA para AsistenteLegal."""

import argparse
import json
from pathlib import Path

import torch
import yaml
from peft import (
    LoraConfig,
    get_peft_model,
    prepare_model_for_kbit_training,
)
from torch.utils.data import Dataset
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    Trainer,
    TrainingArguments,
)


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = ROOT / "training/configs/qlora_qwen_7b.yaml"


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    parser.add_argument("--data", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--model")
    parser.add_argument("--epochs", type=float)
    parser.add_argument("--max-len", type=int)
    parser.add_argument("--lr", type=float)
    parser.add_argument("--grad-accum", type=int)
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Reanudar desde el último checkpoint disponible.",
    )
    return parser.parse_args()


class SFTData(Dataset):
    """Calcula la pérdida exclusivamente sobre la respuesta del asistente."""

    def __init__(self, path, tokenizer, max_length):
        self.rows = []
        dropped = 0

        with open(path, encoding="utf-8") as file:
            for line_number, line in enumerate(file, 1):
                if not line.strip():
                    continue

                record = json.loads(line)
                messages = record.get("messages")

                if not isinstance(messages, list) or len(messages) < 2:
                    raise ValueError(
                        f"Registro {line_number}: messages inválido."
                    )

                if messages[-1].get("role") != "assistant":
                    raise ValueError(
                        f"Registro {line_number}: falta respuesta assistant."
                    )

                prompt = tokenizer.apply_chat_template(
                    messages[:-1],
                    tokenize=False,
                    add_generation_prompt=True,
                )

                full = tokenizer.apply_chat_template(
                    messages,
                    tokenize=False,
                )

                prompt_ids = tokenizer(
                    prompt,
                    add_special_tokens=False,
                )["input_ids"]

                full_ids = tokenizer(
                    full,
                    add_special_tokens=False,
                )["input_ids"]

                if full_ids[:len(prompt_ids)] != prompt_ids:
                    raise ValueError(
                        f"Registro {line_number}: el prompt no coincide "
                        "con el prefijo de la conversación completa."
                    )

                if len(full_ids) > max_length:
                    dropped += 1
                    continue

                labels = (
                    [-100] * len(prompt_ids)
                    + full_ids[len(prompt_ids):]
                )

                if not any(token != -100 for token in labels):
                    dropped += 1
                    continue

                self.rows.append({
                    "input_ids": full_ids,
                    "labels": labels,
                })

        print(
            f"Dataset: {len(self.rows)} ejemplos válidos; "
            f"{dropped} descartados."
        )

        if not self.rows:
            raise ValueError(
                "Dataset vacío. No se puede iniciar el entrenamiento."
            )

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        return self.rows[index]


def make_collator(tokenizer):
    def collate(batch):
        max_size = max(len(item["input_ids"]) for item in batch)

        ids = torch.full(
            (len(batch), max_size),
            tokenizer.pad_token_id,
            dtype=torch.long,
        )
        labels = torch.full(
            (len(batch), max_size),
            -100,
            dtype=torch.long,
        )
        attention = torch.zeros(
            (len(batch), max_size),
            dtype=torch.long,
        )

        for index, item in enumerate(batch):
            size = len(item["input_ids"])

            ids[index, :size] = torch.tensor(
                item["input_ids"], dtype=torch.long
            )
            labels[index, :size] = torch.tensor(
                item["labels"], dtype=torch.long
            )
            attention[index, :size] = 1

        return {
            "input_ids": ids,
            "labels": labels,
            "attention_mask": attention,
        }

    return collate


def main():
    args = parse_args()

    config_path = Path(args.config)
    with open(config_path, encoding="utf-8") as file:
        config = yaml.safe_load(file)

    training = config["training"]
    lora = config["lora"]
    quant = config["quantization"]

    model_name = args.model or config["model"]
    epochs = args.epochs or training["epochs"]
    max_length = args.max_len or training["max_length"]
    learning_rate = args.lr or training["learning_rate"]
    grad_accum = args.grad_accum or training["gradient_accumulation_steps"]

    data_path = Path(args.data)
    output_path = Path(args.out)

    if not data_path.exists():
        raise FileNotFoundError(f"No existe el dataset: {data_path}")

    if not torch.cuda.is_available():
        raise RuntimeError(
            "No se detectó GPU CUDA. Ejecuta este entrenamiento "
            "en un entorno GPU de Colab."
        )

    print("GPU:", torch.cuda.get_device_name(0))
    print("Modelo:", model_name)
    print("Dataset:", data_path)
    print("Salida:", output_path)

    gpu_major, gpu_minor = torch.cuda.get_device_capability(0)

    use_bf16 = gpu_major >= 8
    dtype = torch.bfloat16 if use_bf16 else torch.float16

    print("Compute capability:", f"{gpu_major}.{gpu_minor}")
    print("Precisión seleccionada:", "BF16" if use_bf16 else "FP16")

    tokenizer = AutoTokenizer.from_pretrained(model_name)

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    tokenizer.padding_side = "right"

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=quant["load_in_4bit"],
        bnb_4bit_quant_type=quant["quant_type"],
        bnb_4bit_use_double_quant=quant["double_quant"],
        bnb_4bit_compute_dtype=dtype,
    )

    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        device_map={"": 0},
        torch_dtype=dtype,
        quantization_config=bnb_config,
    )

    model.config.use_cache = False

    model = prepare_model_for_kbit_training(
        model,
        use_gradient_checkpointing=True,
    )

    model = get_peft_model(
        model,
        LoraConfig(
            r=lora["rank"],
            lora_alpha=lora["alpha"],
            lora_dropout=lora["dropout"],
            task_type="CAUSAL_LM",
            target_modules=lora["target_modules"],
        ),
    )

    model.print_trainable_parameters()

    dataset = SFTData(data_path, tokenizer, max_length)

    checkpoint_dir = output_path / "checkpoints"
    checkpoints = []

    if args.resume and checkpoint_dir.exists():
        checkpoints = list(checkpoint_dir.glob("checkpoint-*"))
        checkpoints.sort(
            key=lambda path: int(path.name.split("-")[-1])
        )

    if args.resume and not checkpoints:
        raise RuntimeError(
            "Se solicitó reanudar, pero no existen checkpoints."
        )

    resume_path = str(checkpoints[-1]) if checkpoints else None

    if resume_path:
        print("Reanudando desde:", resume_path)
    else:
        print("Iniciando entrenamiento nuevo.")

    training_args = TrainingArguments(
        output_dir=str(checkpoint_dir),
        per_device_train_batch_size=training["batch_size"],
        gradient_accumulation_steps=grad_accum,
        num_train_epochs=epochs,
        learning_rate=learning_rate,
        lr_scheduler_type=training["lr_scheduler"],
        warmup_ratio=training["warmup_ratio"],
        logging_steps=training["logging_steps"],
        save_strategy=training["save_strategy"],
        save_total_limit=training["save_total_limit"],
        optim=training["optimizer"],
        fp16=not use_bf16,
        bf16=use_bf16,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        report_to="none",
        remove_unused_columns=False,
        seed=training["seed"],
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=dataset,
        data_collator=make_collator(tokenizer),
    )

    trainer.train(resume_from_checkpoint=resume_path)

    output_path.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(output_path)
    tokenizer.save_pretrained(output_path)

    print("Adaptador guardado en:", output_path)


if __name__ == "__main__":
    main()
