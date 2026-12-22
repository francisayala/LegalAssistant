"""Servidor de inferencia para Colab: modelo base 4-bit + adaptadores C y D conmutables por petición.
adapter = 'base' (sin adaptador, sistemas A/B) | 'C' | 'D'"""
import os, threading
from pathlib import Path

import torch
from fastapi import FastAPI, Header, HTTPException
from pydantic import BaseModel
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

MODEL = os.getenv("BASE_MODEL", "Qwen/Qwen2.5-7B-Instruct")
ADAPTERS = {"C": os.getenv("ADAPTER_C", ""), "D": os.getenv("ADAPTER_D", "")}
TOKEN = os.getenv("LLM_TOKEN", "")

tok = AutoTokenizer.from_pretrained(MODEL)
dtype = torch.bfloat16 if torch.cuda.get_device_capability()[0] >= 8 else torch.float16
model = AutoModelForCausalLM.from_pretrained(
    MODEL, device_map={"": 0}, torch_dtype=dtype,
    quantization_config=BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=dtype))
loaded = []
for name, path in ADAPTERS.items():
    if path and (Path(path) / "adapter_config.json").exists():
        model = PeftModel.from_pretrained(model, path, adapter_name=name) if not loaded else (model.load_adapter(path, adapter_name=name) or model)
        loaded.append(name)
model.eval()
print("Adaptadores cargados:", loaded or "ninguno (solo modelo base)")

lock = threading.Lock()
app = FastAPI()


class Req(BaseModel):
    adapter: str = "base"
    messages: list[dict]
    max_new_tokens: int = 450


@app.get("/health")
def health():
    return {"ok": True, "adapters": loaded}


@app.post("/generate")
def generate(req: Req, x_token: str = Header(default="")):
    if TOKEN and x_token != TOKEN:
        raise HTTPException(401, "token inválido")
    if req.adapter != "base" and req.adapter not in loaded:
        raise HTTPException(400, f"adaptador '{req.adapter}' no cargado (cargados: {loaded})")
    prompt = tok.apply_chat_template(req.messages, tokenize=False, add_generation_prompt=True)
    ids = tok(prompt, return_tensors="pt", add_special_tokens=False).to(model.device)
    with lock, torch.no_grad():
        if not loaded:
            out = model.generate(**ids, max_new_tokens=req.max_new_tokens, do_sample=False)
        elif req.adapter == "base":
            with model.disable_adapter():
                out = model.generate(**ids, max_new_tokens=req.max_new_tokens, do_sample=False)
        else:
            model.set_adapter(req.adapter)
            out = model.generate(**ids, max_new_tokens=req.max_new_tokens, do_sample=False)
    return {"text": tok.decode(out[0][ids["input_ids"].shape[1]:], skip_special_tokens=True)}
