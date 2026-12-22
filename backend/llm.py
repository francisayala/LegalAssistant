"""Cliente del modelo. El modelo vive en Colab (training/inference_server.py) y se expone con un túnel.
LLM_MODE=stub devuelve respuestas falsas para probar el backend sin GPU."""
import os
import httpx

LLM_MODE = os.getenv("LLM_MODE", "remote")
LLM_URL = os.getenv("LLM_URL", "").rstrip("/")
LLM_TOKEN = os.getenv("LLM_TOKEN", "")


class LLMUnavailable(RuntimeError):
    pass


async def generate(adapter: str, messages: list[dict], max_new_tokens: int = 450) -> str:
    """adapter: 'base' (sin adaptador), 'C' o 'D'."""
    if LLM_MODE == "stub":
        user = messages[-1]["content"]
        if "pizza" in user.lower():
            return "[SIN_BASE_LEGAL] Pregunta fuera del derecho migratorio ruso."
        return "Respuesta simulada [1] con apoyo en la norma recuperada." if "Context:" in user else "Respuesta simulada (115-ФЗ, ст. 5)."
    if not LLM_URL:
        raise LLMUnavailable("LLM_URL no está configurada. Arranca el servidor de Colab y exporta LLM_URL.")
    try:
        async with httpx.AsyncClient(timeout=300) as c:
            r = await c.post(
                f"{LLM_URL}/generate",
                json={"adapter": adapter, "messages": messages, "max_new_tokens": max_new_tokens},
                headers={"X-Token": LLM_TOKEN},
            )
            r.raise_for_status()
            return r.json()["text"]
    except httpx.HTTPError as e:
        raise LLMUnavailable(f"El servidor del modelo no responde: {e}") from e
