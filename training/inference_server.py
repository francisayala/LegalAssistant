
"""
Servidor de inferencia para Google Colab.

Modelo base: Qwen2.5-7B-Instruct (4-bit NF4).
Adaptadores:
    base -> sistemas A/B
    C    -> sistema C
    D    -> sistemas D/E

Endpoints:
    GET  /health
    POST /generate
"""

import logging
import os
import secrets
import threading
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

import torch
from fastapi import FastAPI, Header, HTTPException
from pydantic import BaseModel, ConfigDict, Field
from peft import PeftModel
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
)


# ============================================================
# CONFIGURATION
# ============================================================

MODEL_NAME = os.getenv(
    "BASE_MODEL",
    "Qwen/Qwen2.5-7B-Instruct",
)

ADAPTER_PATHS = {
    "C": os.getenv("ADAPTER_C", "").strip(),
    "D": os.getenv("ADAPTER_D", "").strip(),
}

API_TOKEN = os.getenv("LLM_TOKEN", "").strip()

MAX_ALLOWED_TOKENS = 1024

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)

logger = logging.getLogger("asistentelegal.inference")


# ============================================================
# GLOBAL STATE
# ============================================================

state = {
    "model": None,
    "tokenizer": None,
    "adapters": [],
    "dtype": None,
    "gpu": None,
}

generation_lock = threading.Lock()


# ============================================================
# MODEL LOADING
# ============================================================

def load_model():
    """Carga Qwen en 4-bit y los adaptadores disponibles."""

    if not torch.cuda.is_available():
        raise RuntimeError(
            "No se detectó una GPU CUDA. "
            "Ejecuta este servidor en un entorno Colab con GPU."
        )

    gpu_name = torch.cuda.get_device_name(0)

    major, minor = torch.cuda.get_device_capability(0)
    
    dtype = (
        torch.bfloat16
        if major >= 8 
        else torch.float16
    )

    logger.info("GPU detectada: %s", gpu_name)
    logger.info("Modelo base: %s", MODEL_NAME)
    logger.info("Precisión: %s", dtype)

    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_NAME,
        trust_remote_code=False,
    )

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    quantization_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=dtype,
    )

    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        device_map={"": 0},
        torch_dtype=dtype,
        quantization_config=quantization_config,
        trust_remote_code=False,
    )

    loaded_adapters = []

    for adapter_name, adapter_path in ADAPTER_PATHS.items():

        if not adapter_path:
            logger.info(
                "Adaptador %s no configurado. Se omitirá.",
                adapter_name,
            )
            continue

        path = Path(adapter_path)

        if not path.is_dir():
            raise FileNotFoundError(
                f"No existe la carpeta del adaptador {adapter_name}: {path}"
            )

        if not (path / "adapter_config.json").is_file():
            raise FileNotFoundError(
                f"Falta adapter_config.json en {path}"
            )

        logger.info("Cargando adaptador %s desde %s", adapter_name, path)

        if not loaded_adapters:
            model = PeftModel.from_pretrained(
                model,
                str(path),
                adapter_name=adapter_name,
                is_trainable=False,
            )
        else:
            model.load_adapter(
                str(path),
                adapter_name=adapter_name,
                is_trainable=False,
            )

        loaded_adapters.append(adapter_name)

    model.eval()

    state["model"] = model
    state["tokenizer"] = tokenizer
    state["adapters"] = loaded_adapters
    state["dtype"] = str(dtype)
    state["gpu"] = gpu_name

    logger.info("Modelo cargado correctamente.")
    logger.info("Adaptadores disponibles: %s", loaded_adapters or "ninguno")


# ============================================================
# APPLICATION LIFESPAN
# ============================================================

@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("Iniciando servidor AsistenteLegal...")

    load_model()

    yield

    logger.info("Cerrando servidor AsistenteLegal...")

    state["model"] = None
    state["tokenizer"] = None
    state["adapters"] = []

    if torch.cuda.is_available():
        torch.cuda.empty_cache()


app = FastAPI(
    title="AsistenteLegal Inference API",
    version="1.0.0",
    lifespan=lifespan,
)


# ============================================================
# REQUEST SCHEMAS
# ============================================================

class ChatMessage(BaseModel):
    model_config = ConfigDict(extra="forbid")

    role: Literal["system", "user", "assistant"]
    content: str = Field(min_length=1, max_length=12000)


class GenerateRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    adapter: Literal["base", "C", "D"] = "base"

    messages: list[ChatMessage] = Field(
        min_length=1,
        max_length=20,
    )

    max_new_tokens: int = Field(
        default=450,
        ge=1,
        le=MAX_ALLOWED_TOKENS,
    )


# ============================================================
# AUTHENTICATION
# ============================================================

def verify_token(provided_token: str):

    if API_TOKEN and not secrets.compare_digest(
        provided_token,
        API_TOKEN,
    ):
        raise HTTPException(
            status_code=401,
            detail="Token de autenticación inválido.",
        )


# ============================================================
# HEALTH CHECK
# ============================================================

@app.get("/health")
def health():

    model_ready = state["model"] is not None

    return {
        "ok": model_ready,
        "model": MODEL_NAME,
        "cuda": torch.cuda.is_available(),
        "gpu": state["gpu"],
        "dtype": state["dtype"],
        "adapters": state["adapters"],
        "max_new_tokens": MAX_ALLOWED_TOKENS,
    }


# ============================================================
# TEXT GENERATION
# ============================================================

@app.post("/generate")
def generate(
    req: GenerateRequest,
    x_token: str = Header(default="", alias="X-Token"),
):

    verify_token(x_token)

    model = state["model"]
    tokenizer = state["tokenizer"]
    loaded_adapters = state["adapters"]

    if model is None or tokenizer is None:
        raise HTTPException(
            status_code=503,
            detail="El modelo todavía no está disponible.",
        )

    if req.adapter in ("C", "D") and req.adapter not in loaded_adapters:
        raise HTTPException(
            status_code=400,
            detail=(
                f"El adaptador '{req.adapter}' no está cargado. "
                f"Disponibles: {loaded_adapters}"
            ),
        )

    messages = [
        message.model_dump()
        for message in req.messages
    ]

    if messages[-1]["role"] != "user":
        raise HTTPException(
            status_code=422,
            detail="El último mensaje debe tener el rol 'user'.",
        )

    try:

        prompt = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )

        inputs = tokenizer(
            prompt,
            return_tensors="pt",
            add_special_tokens=False,
        ).to(model.device)

        input_length = inputs["input_ids"].shape[1]

        with generation_lock, torch.inference_mode():

            if req.adapter == "base" and loaded_adapters:

                with model.disable_adapter():
                    outputs = model.generate(
                        **inputs,
                        max_new_tokens=req.max_new_tokens,
                        do_sample=False,
                        pad_token_id=tokenizer.pad_token_id,
                        eos_token_id=tokenizer.eos_token_id,
                    )

            else:

                if req.adapter != "base":
                    model.set_adapter(req.adapter)

                outputs = model.generate(
                    **inputs,
                    max_new_tokens=req.max_new_tokens,
                    do_sample=False,
                    pad_token_id=tokenizer.pad_token_id,
                    eos_token_id=tokenizer.eos_token_id,
                )

        generated_tokens = outputs[0][input_length:]

        answer = tokenizer.decode(
            generated_tokens,
            skip_special_tokens=True,
        ).strip()

        return {
            "text": answer,
        }

    except torch.cuda.OutOfMemoryError:

        logger.exception("Memoria GPU insuficiente durante la generación.")

        torch.cuda.empty_cache()

        raise HTTPException(
            status_code=503,
            detail="Memoria GPU insuficiente para generar la respuesta.",
        )

    except HTTPException:
        raise

    except Exception:

        logger.exception("Error durante la generación.")

        raise HTTPException(
            status_code=500,
            detail="Error interno durante la generación de texto.",
        )
