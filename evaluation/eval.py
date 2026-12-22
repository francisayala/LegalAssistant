"""Evalúa los sistemas A-E sobre data/datasets/test.jsonl con métricas automáticas.
Uso (con el servidor de Colab y LLM_URL ya configurados), desde la raíz:
  python evaluation/eval.py --systems A B C D E --limit 60
Métricas: cita correcta (grounded), rechazo falso (grounded), rechazo correcto (removed/oos),
artículos inventados (cualquier 'NNN-ФЗ ст. X' que no existe en el corpus). La 'corrección' del contenido
necesita juez (humano o LLM) y no se calcula aquí."""
import argparse, asyncio, collections, json, re, sys
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from backend.pipeline import run_query
from backend.rag import Retriever
from backend.schemas import QueryRequest

REF = re.compile(r"(\d{2,3}-ФЗ)[^\d\n]{0,14}?ст\w*\.?\s*(\d+(?:\.\d+)?)")


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--systems", nargs="+", default=list("ABCDE"))
    ap.add_argument("--limit", type=int, default=60)
    a = ap.parse_args()
    ret = Retriever(ROOT / "data/processed/corpus.jsonl", ROOT / "data/processed/embeddings.npy")
    exists = set(ret.keys)
    test = [json.loads(l) for l in open(ROOT / "data/datasets/test.jsonl", encoding="utf-8")][: a.limit]
    today = date.today().isoformat()
    rows = {}
    for sysm in a.systems:
        m = collections.Counter()
        for t in test:
            gold = (t.get("gold_law"), t.get("gold_number"))
            excl = frozenset([gold]) if t["type"] == "removed" else frozenset()
            req = QueryRequest(question=t["question"], language=t["language"], system_mode=sysm, reference_date=today)
            r = await run_query(req, ret, excl)
            m[t["type"]] += 1
            m["inventados"] += sum((l, n) not in exists for l, n in REF.findall(r.answer))
            if t["type"] == "grounded":
                m["g_cita_ok"] += any(f"{gold[0]} Ст. {gold[1]}" == c or f"{gold[0]} ст. {gold[1]}" == c for c in r.citations)
                m["g_rechazo_falso"] += r.abstained
            else:
                m["rechazo_ok"] += r.abstained
        g, ng = m["grounded"] or 1, (m["removed"] + m["oos"]) or 1
        rows[sysm] = {"cita_correcta": round(m["g_cita_ok"] / g, 2), "rechazo_falso": round(m["g_rechazo_falso"] / g, 2),
                      "rechazo_correcto": round(m["rechazo_ok"] / ng, 2), "articulos_inventados": m["inventados"], "n": len(test)}
        print(sysm, rows[sysm])
    (ROOT / "evaluation/results.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")


asyncio.run(main())
