"""Genera el dataset de instrucciones con Claude a partir del corpus.
  D (RAG): ~65% contexto correcto + distractores | ~20% artículo retirado -> abstención | ~15% fuera de tema -> abstención
  C (sin contexto): preguntas respondidas con cita (ley, art.) + las de fuera de tema -> abstención
Uso:  ANTHROPIC_API_KEY=... python data/scripts/make_dataset.py --n-articles 300
      python data/scripts/make_dataset.py --stub      (prueba sin API ni coste)"""
import argparse, json, os, random, re, sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from backend.rag import Retriever
from common.prompts import ABSTAIN_MARKER, ABSTAIN_TEXT, MAX_PASSAGE_CHARS, build_messages

LANGS = ["es", "ru", "en"]
LANG_FULL = {"es": "Spanish", "ru": "Russian", "en": "English"}
QA_PROMPT = """You write training data for a Russian migration-law assistant.
Provision ({law} {article}, {title}):
\"\"\"{text}\"\"\"
Write ONE realistic question a foreign resident might ask that this provision answers, and a concise answer (max 110 words) based ONLY on the provision. Both in {lang}. Put the marker [[CIT]] right after each claim taken from the provision (at least once). Do not say "the provision" or "the text" in the question. Reply with JSON only: {{"question": "...", "answer": "..."}}"""
OOS_PROMPT = "Write 30 diverse user questions that are NOT about Russian migration law (cooking, sports, programming, taxes, medicine, travel tips, etc.). Language: {lang}. Reply with a JSON list of strings only."


def ask_claude(prompt, max_tokens=700):
    import anthropic
    client = ask_claude.client = getattr(ask_claude, "client", None) or anthropic.Anthropic()
    r = client.messages.create(model=os.getenv("ANTHROPIC_MODEL", "claude-sonnet-5-6"), max_tokens=max_tokens,
                               messages=[{"role": "user", "content": prompt}])
    return r.content[0].text


def parse_json(txt, opener):
    m = re.search(r"\{.*\}" if opener == "{" else r"\[.*\]", txt, re.S)
    return json.loads(m.group(0))


def gen_qa(task, stub):
    doc, k, lang = task
    if stub:
        return {"question": f"[{lang}] ¿Qué establece {doc['law']} {doc['article']}?", "answer": f"Según la norma [[CIT]] se regula: {doc['title']}."}
    p = QA_PROMPT.format(law=doc["law"], article=doc["article"], title=doc["title"], text=doc["text"][:MAX_PASSAGE_CHARS], lang=LANG_FULL[lang])
    for _ in range(2):
        try:
            return parse_json(ask_claude(p), "{")
        except Exception:
            continue
    return None


def load_jsonl(p):
    return [json.loads(l) for l in open(p, encoding="utf-8")] if Path(p).exists() else []


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-articles", type=int, default=300)
    ap.add_argument("--qa-per-article", type=int, default=2)
    ap.add_argument("--stub", action="store_true")
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    rng = random.Random(a.seed)
    out = ROOT / "data/datasets"; out.mkdir(parents=True, exist_ok=True)

    ret = Retriever(ROOT / "data/processed/corpus.jsonl")  # solo BM25: distractores léxicamente parecidos
    latest = {}
    for d in ret.docs:
        k = (d["law"], d["number"])
        if k not in latest or d["version_date"] > latest[k]["version_date"]:
            latest[k] = d
    arts = list(latest.values()); rng.shuffle(arts)
    n_test = max(1, len(arts) // 10)
    test_arts, train_arts = arts[:n_test], arts[n_test:][: a.n_articles]

    # 1) Pares pregunta/respuesta (con caché para no pagar dos veces)
    raw_path = out / ("qa_raw_stub.jsonl" if a.stub else "qa_raw.jsonl")
    cache = {(r["id"], r["k"]): r for r in load_jsonl(raw_path)}
    tasks = [(d, k, LANGS[(i + k) % 3]) for i, d in enumerate(train_arts + test_arts) for k in range(a.qa_per_article) if (d["id"], k) not in cache]
    print(f"{len(tasks)} pares por generar ({len(cache)} en caché)")
    with ThreadPoolExecutor(4) as ex, open(raw_path, "a", encoding="utf-8") as f:
        for (d, k, lang), qa in zip(tasks, ex.map(lambda t: gen_qa(t, a.stub), tasks)):
            if qa and qa.get("question") and "[[CIT]]" in qa.get("answer", ""):
                rec = {"id": d["id"], "k": k, "lang": lang, **qa}
                cache[(d["id"], k)] = rec; f.write(json.dumps(rec, ensure_ascii=False) + "\n"); f.flush()

    # 2) Preguntas fuera de tema
    oos_path = out / ("oos_raw_stub.jsonl" if a.stub else "oos_raw.jsonl")
    oos = load_jsonl(oos_path)
    if not oos:
        for lang in LANGS:
            qs = [f"[{lang}] ¿Cómo se hace una pizza {i}?" for i in range(30)] if a.stub else parse_json(ask_claude(OOS_PROMPT.format(lang=LANG_FULL[lang]), 2000), "[")
            oos += [{"lang": lang, "question": q} for q in qs]
        with open(oos_path, "w", encoding="utf-8") as f:
            f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in oos)
    rng.shuffle(oos)
    cut = int(len(oos) * 0.85); oos_train, oos_test = oos[:cut], oos[cut:]

    by_id = {d["id"]: d for d in arts}
    train_ids = {d["id"] for d in train_arts}
    qa_train = [r for r in cache.values() if r["id"] in train_ids]
    qa_test = [r for r in cache.values() if r["id"] in {d["id"] for d in test_arts}]

    def contexts(gold, with_gold):
        near = ret.search(gold["text"][:500], "9999-12-31", k=rng.randint(2, 4), exclude={(gold["law"], gold["number"])})
        ps = near + ([gold] if with_gold else [])
        rng.shuffle(ps)
        return ps

    def msg(q, lang, passages, answer):
        return {"messages": build_messages(q, lang, passages) + [{"role": "assistant", "content": answer}]}

    train_c, train_d = [], []
    for r in qa_train:
        gold, lang, q = by_id[r["id"]], r["lang"], r["question"]
        train_c.append(msg(q, lang, None, r["answer"].replace("[[CIT]]", f"({gold['law']}, ст. {gold['number']})")))
        if rng.random() < 0.65 / 0.85:
            ps = contexts(gold, True)
            pos = next(i for i, p in enumerate(ps, 1) if p["id"] == gold["id"])
            train_d.append(msg(q, lang, ps, r["answer"].replace("[[CIT]]", f"[{pos}]")))
        else:
            train_d.append(msg(q, lang, contexts(gold, False), f"{ABSTAIN_MARKER} {ABSTAIN_TEXT[lang]}"))
    for i in range(round(len(qa_train) * 15 / 85)):
        o = oos_train[i % len(oos_train)]
        ps = rng.sample(arts, 3)
        train_d.append(msg(o["question"], o["lang"], ps, f"{ABSTAIN_MARKER} {ABSTAIN_TEXT[o['lang']]}"))
        train_c.append(msg(o["question"], o["lang"], None, f"{ABSTAIN_MARKER} {ABSTAIN_TEXT[o['lang']]}"))

    test = []
    for r in qa_test:
        g = by_id[r["id"]]
        base = {"language": r["lang"], "question": r["question"], "gold_law": g["law"], "gold_number": g["number"]}
        test += [{**base, "type": "grounded"}, {**base, "type": "removed"}]
    test += [{"type": "oos", "language": o["lang"], "question": o["question"]} for o in oos_test]

    rng.shuffle(train_c); rng.shuffle(train_d)
    for name, rows in [("train_C", train_c), ("train_D", train_d), ("test", test)]:
        with open(out / f"{name}.jsonl", "w", encoding="utf-8") as f:
            f.writelines(json.dumps(x, ensure_ascii=False) + "\n" for x in rows)
        print(name, len(rows))


if __name__ == "__main__":
    main()
