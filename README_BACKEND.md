# Backend + entrenamiento (Russian Legal Assistant)

Copia estas carpetas a la raíz de tu proyecto (junto a `frontend/`). Todo se ejecuta **desde la raíz**.

## Flujo (en tu máquina, salvo el paso 4)
1. **Leyes.** Guarda el texto de cada ley en `data/raw/` como `115-FZ__2025-01-01.txt` (ley + fecha de la redacción).
   Puedes añadir una redacción anterior (`115-FZ__2022-01-01.txt`) para que el filtro por fecha funcione. Igual para 109-FZ y 114-FZ.
   El texto debe tener líneas tipo `Статья 20. Название`. Fuentes oficiales: pravo.gov.ru / consultant.ru.
2. `pip install -r backend/requirements.txt`
3. `python data/scripts/build_corpus.py` y `python data/scripts/build_index.py` (embeddings, unos minutos en CPU).
4. **Dataset** (usa la API de Claude, coste moderado): `export ANTHROPIC_API_KEY=...` y
   `python data/scripts/make_dataset.py --n-articles 300`. Revisa a mano ~30 ejemplos de `data/datasets/train_D.jsonl`.
   Prueba antes sin gastar: `--stub`.
5. Comprime el proyecto **sin `frontend/` ni `node_modules`** como `rla_project.zip` y súbelo a Drive en `MyDrive/rla/`.
6. **Colab:** abre `training/colab_qlora.ipynb`, ejecuta de arriba abajo (entrena C y D, levanta el servidor y el túnel). Copia la `LLM_URL` que imprime.
7. **Backend local:**
   `LLM_URL=https://xxxx.trycloudflare.com LLM_TOKEN=cambia-este-token uvicorn backend.main:app --port 8000`
8. **Frontend:** en `frontend/.env` pon `VITE_API_URL=http://localhost:8000` y `VITE_USE_MOCK=false`.
9. **Evaluación:** `python evaluation/eval.py --systems A B C D E --limit 60` (resultados en `evaluation/results.json`).

Sin GPU: `LLM_MODE=stub uvicorn backend.main:app` responde con textos falsos para probar la integración.

## Sistemas
| | Modelo | Contexto | Prompt |
|---|---|---|---|
| A | base | no | sin contexto |
| B | base | RAG híbrido | RAG |
| C | QLoRA-C | no | sin contexto |
| D | QLoRA-D | RAG híbrido | RAG |
| E | QLoRA-D | RAG con la pregunta traducida al ruso | RAG |

A/C y B/D comparten prompt: la única diferencia es el fine-tuning. Los prompts están en `common/prompts.py`
(compartido por dataset, entrenamiento y servidor; si lo cambias, regenera y reentrena).

## Notas
- Modelo base por defecto: `Qwen/Qwen2.5-7B-Instruct` (4-bit). Si la T4 va lenta: `--model Qwen/Qwen2.5-3B-Instruct` en el entrenamiento y `BASE_MODEL` en el servidor.
- La URL del túnel cambia cada vez que reinicias Colab.
- Ningún texto legal ni dato de prueba viene incluido: el corpus debes aportarlo tú.
