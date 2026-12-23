
"""Entrenamiento QLoRA para AsistenteLegal.

Características:
- QLoRA 4-bit.
- FP16/BF16 automático según GPU.
- Pérdida exclusivamente sobre respuestas del asistente.
- Cálculo compatible de warmup_steps.
- Checkpoints independientes del adaptador final.
- Reanudación desde el último checkpoint válido.
- Compatible con almacenamiento persistente en Google Drive.
"""

import argparse
import json
import math
import re
import inspect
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


# ============================================================
# ARGUMENTOS
# ============================================================

def parse_args():
    parser = argparse.ArgumentParser(
        description="Entrenamiento QLoRA de AsistenteLegal."
    )

    parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    parser.add_argument("--data", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--checkpoint-dir")

    parser.add_argument("--model")
    parser.add_argument("--epochs", type=float)
    parser.add_argument("--max-len", type=int)
    parser.add_argument("--lr", type=float)
    parser.add_argument("--grad-accum", type=int)

    parser.add_argument(
        "--resume",
        action="store_true",
        help="Reanudar desde el último checkpoint válido."
    )

    return parser.parse_args()


# ============================================================
# DATASET
# ============================================================

class SFTData(Dataset):
    """Calcula la pérdida exclusivamente sobre la respuesta assistant."""

    def __init__(self, path, tokenizer, max_length):
        self.rows = []
        self.lengths = []
        self.dropped = 0

        path = Path(path)

        with path.open(encoding="utf-8") as file:

            for line_number, line in enumerate(file, 1):

                if not line.strip():
                    continue

                try:
                    record = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise ValueError(
                        f"JSON inválido en línea {line_number}: {exc}"
                    ) from exc

                messages = record.get("messages")

                if not isinstance(messages, list) or len(messages) < 2:
                    raise ValueError(
                        f"Registro {line_number}: messages inválido."
                    )

                if not isinstance(messages[-1], dict):
                    raise ValueError(
                        f"Registro {line_number}: mensaje final inválido."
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
                    self.dropped += 1
                    continue

                labels = (
                    [-100] * len(prompt_ids)
                    + full_ids[len(prompt_ids):]
                )

                if not any(token != -100 for token in labels):
                    self.dropped += 1
                    continue

                self.rows.append({
                    "input_ids": full_ids,
                    "labels": labels,
                })

                self.lengths.append(len(full_ids))

        print("\n========== DATASET ==========")
        print("Ejemplos válidos:", len(self.rows))
        print("Ejemplos descartados:", self.dropped)

        if self.lengths:
            print("Longitud mínima:", min(self.lengths))
            print("Longitud máxima:", max(self.lengths))
            print(
                "Longitud media:",
                round(sum(self.lengths) / len(self.lengths), 2)
            )

        if not self.rows:
            raise ValueError(
                "Dataset vacío. No se puede iniciar el entrenamiento."
            )

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        return self.rows[index]


# ============================================================
# COLLATOR
# ============================================================

def make_collator(tokenizer):

    def collate(batch):

        max_size = max(
            len(item["input_ids"])
            for item in batch
        )

        batch_size = len(batch)

        ids = torch.full(
            (batch_size, max_size),
            tokenizer.pad_token_id,
            dtype=torch.long,
        )

        labels = torch.full(
            (batch_size, max_size),
            -100,
            dtype=torch.long,
        )

        attention = torch.zeros(
            (batch_size, max_size),
            dtype=torch.long,
        )

        for index, item in enumerate(batch):

            size = len(item["input_ids"])

            ids[index, :size] = torch.tensor(
                item["input_ids"],
                dtype=torch.long,
            )

            labels[index, :size] = torch.tensor(
                item["labels"],
                dtype=torch.long,
            )

            attention[index, :size] = 1

        return {
            "input_ids": ids,
            "labels": labels,
            "attention_mask": attention,
        }

    return collate


# ============================================================
# CHECKPOINTS
# ============================================================

def find_checkpoints(checkpoint_dir):

    if not checkpoint_dir.exists():
        return []

    checkpoints = []

    for path in checkpoint_dir.glob("checkpoint-*"):

        if not path.is_dir():
            continue

        match = re.fullmatch(r"checkpoint-(\d+)", path.name)

        if not match:
            continue

        # Un checkpoint válido debe tener el estado del Trainer.
        if not (path / "trainer_state.json").is_file():
            continue

        checkpoints.append((
            int(match.group(1)),
            path,
        ))

    checkpoints.sort(key=lambda item: item[0])

    return [path for _, path in checkpoints]


# ============================================================
# CONFIGURACIÓN DE TRAINING ARGUMENTS
# ============================================================

def build_training_arguments(
    training,
    checkpoint_dir,
    dataset_size,
    epochs,
    batch_size,
    grad_accum,
    learning_rate,
    use_bf16,
):
    """Construye argumentos compatibles con distintas versiones."""

    batches_per_epoch = math.ceil(
        dataset_size / batch_size
    )

    steps_per_epoch = math.ceil(
        batches_per_epoch / grad_accum
    )

    total_steps = math.ceil(
        steps_per_epoch * epochs
    )

    warmup_ratio = float(
        training.get("warmup_ratio", 0.0)
    )

    if not 0.0 <= warmup_ratio <= 1.0:
        raise ValueError("warmup_ratio debe estar entre 0 y 1.")

    warmup_steps = round(
        total_steps * warmup_ratio
    )

    print("\n========== PLAN DE ENTRENAMIENTO ==========")
    print("Ejemplos:", dataset_size)
    print("Batch size:", batch_size)
    print("Gradient accumulation:", grad_accum)
    print("Pasos estimados por época:", steps_per_epoch)
    print("Épocas:", epochs)
    print("Pasos totales estimados:", total_steps)
    print("Warmup ratio:", warmup_ratio)
    print("Warmup steps:", warmup_steps)

    params = {
        "output_dir": str(checkpoint_dir),

        "per_device_train_batch_size": batch_size,
        "gradient_accumulation_steps": grad_accum,

        "num_train_epochs": epochs,
        "learning_rate": learning_rate,

        "lr_scheduler_type": training["lr_scheduler"],

        # Usamos warmup_steps para evitar incompatibilidades
        # con versiones que no admiten warmup_ratio.
        "warmup_steps": warmup_steps,

        "logging_steps": training["logging_steps"],

        "save_strategy": training["save_strategy"],
        "save_total_limit": training["save_total_limit"],

        "optim": training["optimizer"],

        "fp16": not use_bf16,
        "bf16": use_bf16,

        "gradient_checkpointing": True,

        "report_to": "none",
        "remove_unused_columns": False,

        "seed": training["seed"],

        "logging_first_step": True,
    }

    # Algunos argumentos varían según la versión
    # de Transformers. Solo enviamos los admitidos.
    signature = inspect.signature(
        TrainingArguments.__init__
    )

    supported = signature.parameters

    optional_params = {
        "gradient_checkpointing_kwargs": {
            "use_reentrant": False
        },
        "save_safetensors": True,
        "dataloader_num_workers": 0,
    }

    if "steps" == str(training["save_strategy"]):
        optional_params["save_steps"] = int(
            training.get("save_steps", 100)
        )

    for key, value in optional_params.items():

        if key in supported:
            params[key] = value

    return TrainingArguments(**params)


# ============================================================
# MAIN
# ============================================================

def main():

    args = parse_args()

    config_path = Path(args.config)
    data_path = Path(args.data)
    output_path = Path(args.out)

    checkpoint_dir = (
        Path(args.checkpoint_dir)
        if args.checkpoint_dir
        else output_path / "checkpoints"
    )

    if not config_path.is_file():
        raise FileNotFoundError(
            f"No existe la configuración: {config_path}"
        )

    if not data_path.is_file():
        raise FileNotFoundError(
            f"No existe el dataset: {data_path}"
        )

    with config_path.open(encoding="utf-8") as file:
        config = yaml.safe_load(file)

    training = config["training"]
    lora = config["lora"]
    quant = config["quantization"]

    model_name = args.model or config["model"]

    epochs = (
        args.epochs
        if args.epochs is not None
        else float(training["epochs"])
    )

    max_length = (
        args.max_len
        if args.max_len is not None
        else int(training["max_length"])
    )

    learning_rate = (
        args.lr
        if args.lr is not None
        else float(training["learning_rate"])
    )

    grad_accum = (
        args.grad_accum
        if args.grad_accum is not None
        else int(training["gradient_accumulation_steps"])
    )

    batch_size = int(training["batch_size"])

    if epochs <= 0 or max_length <= 0:
        raise ValueError("epochs y max_length deben ser positivos.")

    if batch_size <= 0 or grad_accum <= 0:
        raise ValueError("batch_size y grad_accum deben ser positivos.")

    if learning_rate <= 0:
        raise ValueError("learning_rate debe ser positivo.")

    output_path.mkdir(parents=True, exist_ok=True)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    # --------------------------------------------------------
    # GPU
    # --------------------------------------------------------

    if not torch.cuda.is_available():
        raise RuntimeError(
            "No se detectó GPU CUDA. "
            "Ejecuta el entrenamiento en Colab con GPU."
        )

    gpu_name = torch.cuda.get_device_name(0)

    gpu_major, gpu_minor = torch.cuda.get_device_capability(0)

    use_bf16 = (
        torch.cuda.is_bf16_supported()
        if hasattr(torch.cuda, "is_bf16_supported")
        else gpu_major >= 8
    )

    dtype = (
        torch.bfloat16
        if use_bf16
        else torch.float16
    )

    total_vram = (
        torch.cuda.get_device_properties(0).total_memory
        / 1024**3
    )

    free_vram = (
        torch.cuda.mem_get_info(0)[0]
        / 1024**3
    )

    print("\n========== ASISTENTELEGAL QLORA ==========")
    print("GPU:", gpu_name)
    print("Compute capability:", f"{gpu_major}.{gpu_minor}")
    print("VRAM total:", round(total_vram, 2), "GB")
    print("VRAM libre:", round(free_vram, 2), "GB")
    print("Precisión:", "BF16" if use_bf16 else "FP16")
    print("Modelo:", model_name)
    print("Dataset:", data_path)
    print("Adaptador final:", output_path)
    print("Checkpoints:", checkpoint_dir)

    # --------------------------------------------------------
    # CHECKPOINTS EXISTENTES
    # --------------------------------------------------------

    checkpoints = find_checkpoints(checkpoint_dir)

    if args.resume:

        if not checkpoints:
            raise RuntimeError(
                "Se solicitó reanudar, pero no existen "
                "checkpoints válidos."
            )

        resume_path = checkpoints[-1]

        print("\nReanudando desde:", resume_path)

    else:

        if checkpoints:
            raise RuntimeError(
                "Ya existen checkpoints en el directorio de salida. "
                "Utiliza --resume para continuar o selecciona "
                "un directorio nuevo para iniciar otro entrenamiento."
            )

        resume_path = None

        print("\nIniciando entrenamiento nuevo.")

    # --------------------------------------------------------
    # TOKENIZER
    # --------------------------------------------------------

    print("\nCargando tokenizer...")

    tokenizer = AutoTokenizer.from_pretrained(
        model_name
    )

    if tokenizer.pad_token is None:

        if tokenizer.eos_token is None:
            raise ValueError(
                "El tokenizer no tiene pad_token ni eos_token."
            )

        tokenizer.pad_token = tokenizer.eos_token

    tokenizer.padding_side = "right"

    # --------------------------------------------------------
    # QUANTIZATION
    # --------------------------------------------------------

    print("\nConfigurando cuantización 4-bit...")

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=quant["load_in_4bit"],
        bnb_4bit_quant_type=quant["quant_type"],
        bnb_4bit_use_double_quant=quant["double_quant"],
        bnb_4bit_compute_dtype=dtype,
    )

    # --------------------------------------------------------
    # MODEL
    # --------------------------------------------------------

    print("\nCargando modelo base...")

    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        device_map={"": 0},
        torch_dtype=dtype,
        quantization_config=bnb_config,
    )

    model.config.use_cache = False
    model.config.pad_token_id = tokenizer.pad_token_id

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

    # --------------------------------------------------------
    # DATASET
    # --------------------------------------------------------

    print("\nPreparando dataset...")

    dataset = SFTData(
        data_path,
        tokenizer,
        max_length,
    )

    # --------------------------------------------------------
    # TRAINING ARGUMENTS
    # --------------------------------------------------------

    training_args = build_training_arguments(
        training=training,
        checkpoint_dir=checkpoint_dir,
        dataset_size=len(dataset),
        epochs=epochs,
        batch_size=batch_size,
        grad_accum=grad_accum,
        learning_rate=learning_rate,
        use_bf16=use_bf16,
    )

    # --------------------------------------------------------
    # TRAINER
    # --------------------------------------------------------

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=dataset,
        data_collator=make_collator(tokenizer),
    )

    # --------------------------------------------------------
    # TRAINING
    # --------------------------------------------------------

    print("\n========== INICIANDO ENTRENAMIENTO ==========")

    trainer.train(
        resume_from_checkpoint=(
            str(resume_path)
            if resume_path
            else None
        )
    )

    # --------------------------------------------------------
    # SAVE FINAL ADAPTER
    # --------------------------------------------------------

    print("\nGuardando adaptador final...")

    trainer.save_model(str(output_path))

    tokenizer.save_pretrained(output_path)

    # --------------------------------------------------------
    # VERIFY
    # --------------------------------------------------------

    adapter_files = [
        "adapter_config.json",
        "adapter_model.safetensors",
    ]

    print("\n========== VERIFICACIÓN FINAL ==========")

    for filename in adapter_files:

        exists = (output_path / filename).is_file()

        print(
            "[OK]" if exists else "[FALTA]",
            filename,
        )

    print("\nAdaptador guardado en:", output_path)
    print("Checkpoints guardados en:", checkpoint_dir)
    print("\n========== ENTRENAMIENTO FINALIZADO ==========")


if __name__ == "__main__":
    main()
