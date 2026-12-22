
"""Generador de datasets jurídicos para AsistenteLegal.

Generación mediante Qwen2.5-7B-Instruct o modo stub.

C: modelo ajustado sin contexto RAG.
D: modelo ajustado con contexto RAG, distractores y abstención.

Distribución objetivo de D:
    65% contexto correcto
    20% contexto sin respuesta
    15% preguntas fuera de tema

La separación train/test se realiza por artículo.
"""

import argparse
import json
import random
import re
import sys
import unicodedata
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from backend.rag import Retriever
from common.prompts import (
    ABSTAIN_MARKER,
    ABSTAIN_TEXT,
    MAX_PASSAGE_CHARS,
    build_messages,
)

LANGS = ["es", "ru", "en"]

LANG_FULL = {
    "es": "Spanish",
    "ru": "Russian",
    "en": "English",
}


QA_PROMPT = """You are generating high-quality training data for a Russian
migration-law legal assistant.

Language: {lang}

LEGAL PROVISION:
Law: {law}
Article: {article}
Title: {title}

TEXT:
\"\"\"
{text}
\"\"\"

TASK:
Create one realistic question that a foreign citizen, migrant, student,
worker or resident might ask about this specific legal provision.

Then write a concise, accurate answer based ONLY on the supplied provision.

REQUIREMENTS:
1. Both question and answer must be entirely in {lang}.
2. The question must sound natural and must not mention this prompt or source.
3. The answer must be legally accurate and not invent requirements.
4. Maximum answer length: 110 words.
5. Put [[CIT]] immediately after every factual claim supported by the provision.
6. Include at least one [[CIT]] marker.
7. Do not invent article numbers or legal references.
8. Return JSON only, with exactly these keys:
   "question" and "answer".

Example format:
{{"question":"...","answer":"... [[CIT]] ..."}}
"""

OOS_PROMPT = """Generate exactly 30 diverse questions in {lang}.

These questions must be OUTSIDE the subject of Russian migration law.

Include a wide variety of topics:
- programming and computer science
- mathematics and science
- cooking and nutrition
- sports
- history and geography
- travel unrelated to immigration
- literature and entertainment
- everyday technology
- personal finance and economics
- general education

IMPORTANT:
- Every question must be genuinely different.
- Do not generate variations of the same question.
- Do not mention migration, visas, residence permits, work permits,
  citizenship, deportation or Russian immigration legislation.
- Use natural language, as real users would.
- Questions must be entirely in {lang}.

Return a JSON array containing exactly 30 strings.
"""


def normalize(text):
    """Normalización para detectar duplicados exactos."""
    text = unicodedata.normalize("NFKC", text.lower())
    text = re.sub(r"[^\w\s]", " ", text)
    return " ".join(text.split())


def parse_json(text, expected_type):
    """Extrae JSON incluso si el modelo añade texto alrededor."""
    text = text.strip()

    try:
        result = json.loads(text)
        if isinstance(result, expected_type):
            return result
    except json.JSONDecodeError:
        pass

    decoder = json.JSONDecoder()

    opener = "{" if expected_type is dict else "["

    for match in re.finditer(re.escape(opener), text):
        try:
            result, _ = decoder.raw_decode(text[match.start():])
            if isinstance(result, expected_type):
                return result
        except json.JSONDecodeError:
            continue

    raise ValueError("No se pudo extraer el JSON generado por Qwen.")


def generate_qwen(model, tokenizer, messages, max_new_tokens=450):
    """Genera texto utilizando un modelo Qwen ya cargado en memoria."""

    prompt = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )

    inputs = tokenizer(
        prompt,
        return_tensors="pt",
    ).to(model.device)

    import torch

    with torch.inference_mode():
        output = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=True,
            temperature=0.65,
            top_p=0.9,
            repetition_penalty=1.08,
            pad_token_id=tokenizer.eos_token_id,
        )

    generated = output[0][inputs["input_ids"].shape[-1]:]

    return tokenizer.decode(
        generated,
        skip_special_tokens=True,
    ).strip()


def append_jsonl(path, record):
    """Guarda un registro inmediatamente, sin sobrescribir los anteriores."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    with open(path, "a", encoding="utf-8") as file:
        file.write(json.dumps(record, ensure_ascii=False) + "\n")
        file.flush()


def clean_qa(question, answer, lang):
    """Limpia marcadores y aplica validaciones básicas de idioma."""

    question = re.sub(r"\[\[CIT\]\]", "", question).strip()
    answer = answer.strip()

    if not question or not answer:
        raise ValueError("Pregunta o respuesta vacía.")

    if "[[CIT]]" not in answer:
        raise ValueError("La respuesta no contiene el marcador [[CIT]].")

    # El marcador estructural debe aparecer una sola vez al final.
    answer = re.sub(r"\s*\[\[CIT\]\]\s*", " ", answer)
    answer = answer.strip() + " [[CIT]]"

    # Comprobación básica del alfabeto.
    letters = [c for c in question + " " + answer if c.isalpha()]

    if not letters:
        raise ValueError("No se detectó texto alfabético.")

    cyrillic = sum(
        "\u0400" <= c <= "\u04FF"
        for c in letters
    )

    latin = sum(
        "A" <= c <= "Z" or "a" <= c <= "z"
        for c in letters
    )

    if lang == "ru" and cyrillic / len(letters) < 0.60:
        raise ValueError("El texto no parece estar suficientemente en ruso.")

    if lang in ("es", "en") and latin / len(letters) < 0.60:
        raise ValueError("El texto no parece estar suficientemente en alfabeto latino.")

    if len(answer.split()) > 140:
        raise ValueError("Respuesta demasiado larga.")

    return question, answer

def gen_qa(task, stub, model=None, tokenizer=None, error_path=None):
    """Genera y valida una pregunta/respuesta jurídica."""

    doc, k, lang = task

    if stub:
        return {
            "question": f"¿Qué establece {doc['law']} {doc['article']}?",
            "answer": f"Según la norma [[CIT]] se regula: {doc['title']}.",
        }

    prompt = QA_PROMPT.format(
        law=doc["law"],
        article=doc["article"],
        title=doc.get("title", ""),
        text=doc["text"][:MAX_PASSAGE_CHARS],
        lang=LANG_FULL[lang],
    )

    for attempt in range(5):
        raw = ""

        try:
            raw = generate_qwen(
                model,
                tokenizer,
                [{"role": "user", "content": prompt}],
                max_new_tokens=450,
            )

            result = parse_json(raw, dict)

            question = result.get("question", "")
            answer = result.get("answer", "")

            if not isinstance(question, str) or not isinstance(answer, str):
                raise ValueError("Question y answer deben ser cadenas.")

            question, answer = clean_qa(question, answer, lang)

            return {
                "question": question,
                "answer": answer,
            }

        except Exception as exc:
            print(
                f"[WARN] QA fallido: {doc['id']} "
                f"k={k} idioma={lang} "
                f"intento={attempt + 1}/5: {exc}"
            )

            # Conserva la salida original para diagnosticar el fallo.
            if error_path is not None:
                append_jsonl(
                    error_path,
                    {
                        "id": doc["id"],
                        "k": k,
                        "lang": lang,
                        "attempt": attempt + 1,
                        "error": str(exc),
                        "raw_output": raw,
                    },
                )

    return None
    """Genera una pregunta y respuesta para un artículo."""

    doc, k, lang = task

    if stub:
        return {
            "question": f"¿Qué establece {doc['law']} {doc['article']}?",
            "answer": f"Según la norma [[CIT]] se regula: {doc['title']}.",
        }

    prompt = QA_PROMPT.format(
        law=doc["law"],
        article=doc["article"],
        title=doc.get("title", ""),
        text=doc["text"][:MAX_PASSAGE_CHARS],
        lang=LANG_FULL[lang],
    )

    for attempt in range(3):
        try:
            raw = generate_qwen(
                model,
                tokenizer,
                [{"role": "user", "content": prompt}],
                max_new_tokens=450,
            )

            result = parse_json(raw, dict)

            question = result.get("question", "").strip()
            answer = result.get("answer", "").strip()

            if not question or not answer:
                continue

            if "[[CIT]]" not in answer:
                continue

            if len(answer.split()) > 140:
                continue

            return {
                "question": question,
                "answer": answer,
            }

        except Exception as exc:
            print(
                f"[WARN] QA fallido: {doc['id']} "
                f"idioma={lang} intento={attempt + 1}: {exc}"
            )

    return None


def generate_oos(lang, stub, model=None, tokenizer=None):
    """Genera preguntas fuera de tema."""

    if stub:
        return [
            {
                "lang": lang,
                "question": f"[{lang}] ¿Cómo se hace una pizza {i}?",
            }
            for i in range(30)
        ]

    prompt = OOS_PROMPT.format(lang=LANG_FULL[lang])

    for attempt in range(3):
        try:
            raw = generate_qwen(
                model,
                tokenizer,
                [{"role": "user", "content": prompt}],
                max_new_tokens=1800,
            )

            questions = parse_json(raw, list)

            cleaned = []
            seen = set()

            for question in questions:
                if not isinstance(question, str):
                    continue

                question = question.strip()
                key = normalize(question)

                if not question or key in seen:
                    continue

                seen.add(key)
                cleaned.append({
                    "lang": lang,
                    "question": question,
                })

            if len(cleaned) >= 20:
                return cleaned[:30]

        except Exception as exc:
            print(
                f"[WARN] OOS fallido: idioma={lang} "
                f"intento={attempt + 1}: {exc}"
            )

    raise RuntimeError(
        f"No fue posible generar suficientes preguntas OOS en {lang}."
    )


def load_jsonl(path):
    path = Path(path)

    if not path.exists():
        return []

    records = []

    with open(path, encoding="utf-8") as file:
        for line in file:
            if line.strip():
                records.append(json.loads(line))

    return records


def save_jsonl(path, records):
    with open(path, "w", encoding="utf-8") as file:
        for record in records:
            file.write(
                json.dumps(record, ensure_ascii=False) + "\n"
            )


def load_model():
    """Carga Qwen solamente si no se proporcionó un modelo existente."""

    import torch
    from transformers import (
        AutoTokenizer,
        AutoModelForCausalLM,
        BitsAndBytesConfig,
    )

    model_name = "Qwen/Qwen2.5-7B-Instruct"

    major, minor = torch.cuda.get_device_capability(0)
    dtype = torch.bfloat16 if major >= 8 else torch.float16

    quantization = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=dtype,
        bnb_4bit_use_double_quant=True,
    )

    tokenizer = AutoTokenizer.from_pretrained(model_name)

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        quantization_config=quantization,
        torch_dtype=dtype,
        device_map="auto",
        low_cpu_mem_usage=True,
    )

    model.eval()

    return model, tokenizer


def main(model=None, tokenizer=None):
    parser = argparse.ArgumentParser()

    parser.add_argument("--n-articles", type=int, default=300)
    parser.add_argument("--qa-per-article", type=int, default=2)
    parser.add_argument("--stub", action="store_true")
    parser.add_argument("--seed", type=int, default=42)

    args = parser.parse_args()

    if args.n_articles < 1 or args.qa_per_article < 1:
        raise ValueError("Los parámetros deben ser positivos.")

    if not args.stub and (model is None or tokenizer is None):
        model, tokenizer = load_model()

    rng = random.Random(args.seed)

    output = ROOT / "data" / "datasets"
    output.mkdir(parents=True, exist_ok=True)

    print("\n========== ASISTENTELEGAL DATA GENERATOR ==========")

    print("Cargando corpus y retriever...")

    retriever = Retriever(
        ROOT / "data" / "processed" / "corpus.jsonl"
    )

    latest = {}

    for doc in retriever.docs:
        key = (doc["law"], doc["number"])

        if (
            key not in latest
            or doc["version_date"] > latest[key]["version_date"]
        ):
            latest[key] = doc

    articles = list(latest.values())
    rng.shuffle(articles)

    if len(articles) < 2:
        raise RuntimeError("No hay suficientes artículos en el corpus.")

    # Separación por artículo antes de generar preguntas.
    n_test = max(1, round(len(articles) * 0.10))

    test_articles = articles[:n_test]
    train_articles = articles[n_test:][:args.n_articles]

    print("Artículos totales:", len(articles))
    print("Artículos train:", len(train_articles))
    print("Artículos test:", len(test_articles))

    # -------------------------------------------------
    # 1. Generación QA multilingüe
    # -------------------------------------------------

    raw_path = output / (
        "qa_raw_stub.jsonl" if args.stub else "qa_raw.jsonl"
    )
    
    error_path = output / "qa_generation_errors.jsonl"

    cache_records = load_jsonl(raw_path)

    cache = {
        (r["id"], r["k"], r["lang"]): r
        for r in cache_records
        if all(key in r for key in ("id", "k", "lang"))
    }

    tasks = []

    for doc in train_articles + test_articles:
        for lang in LANGS:
            for k in range(args.qa_per_article):
                key = (doc["id"], k, lang)

                if key not in cache:
                    tasks.append((doc, k, lang))

    print("\nPares QA pendientes:", len(tasks))
    print("Pares QA en caché:", len(cache))

        # Guardado incremental y recuperación selectiva.
    successful = 0
    failed = 0

    for index, task in enumerate(tasks, start=1):
        doc, k, lang = task
        key = (doc["id"], k, lang)

        # Protección adicional contra duplicados.
        if key in cache:
            continue

        qa = gen_qa(
            task,
            args.stub,
            model,
            tokenizer,
            error_path=error_path,
        )

        if qa:
            record = {
                "id": doc["id"],
                "k": k,
                "lang": lang,
                **qa,
            }

            # Guardar primero en disco y después actualizar la caché.
            append_jsonl(raw_path, record)
            cache[key] = record
            successful += 1

        else:
            failed += 1

        if index % 10 == 0 or index == len(tasks):
            print(
                f"QA procesados: {index}/{len(tasks)} | "
                f"Nuevos válidos: {successful} | "
                f"Fallidos: {failed} | "
                f"Total en caché: {len(cache)}"
            )

    print("\n[QA] Generación incremental terminada.")
    print("[QA] Nuevos registros válidos:", successful)
    print("[QA] Tareas fallidas:", failed)
    print("[QA] Total acumulado:", len(cache))

    train_ids = {d["id"] for d in train_articles}
    test_ids = {d["id"] for d in test_articles}

    by_id = {d["id"]: d for d in articles}

    qa_train = [
        r for r in cache.values()
        if r["id"] in train_ids
    ]

    qa_test = [
        r for r in cache.values()
        if r["id"] in test_ids
    ]

    if not qa_train or not qa_test:
        raise RuntimeError(
            "No se generaron suficientes preguntas para train/test."
        )

    # -------------------------------------------------
    # 2. Preguntas fuera de tema
    # -------------------------------------------------

    oos_path = output / (
        "oos_raw_stub.jsonl" if args.stub else "oos_raw.jsonl"
    )

    oos = load_jsonl(oos_path)

    if not oos:
        print("\nGenerando preguntas fuera de tema...")

        for lang in LANGS:
            generated = generate_oos(
                lang,
                args.stub,
                model,
                tokenizer,
            )
            oos.extend(generated)

        save_jsonl(oos_path, oos)

    # Deduplicación exacta.
    unique_oos = {}
    for record in oos:
        key = (record["lang"], normalize(record["question"]))
        unique_oos[key] = record

    oos = list(unique_oos.values())

    rng.shuffle(oos)

    cut = int(len(oos) * 0.85)

    oos_train = oos[:cut]
    oos_test = oos[cut:]

    if not oos_train or not oos_test:
        raise RuntimeError("No hay suficientes preguntas OOS.")

    # -------------------------------------------------
    # 3. Preparación de contextos RAG
    # -------------------------------------------------

    def contexts(gold, with_gold):
        near = retriever.search(
            gold["text"][:500],
            "9999-12-31",
            k=rng.randint(2, 4),
            exclude={(gold["law"], gold["number"])},
        )

        passages = near + ([gold] if with_gold else [])
        rng.shuffle(passages)

        return passages

    def make_message(question, lang, passages, answer):
        messages = build_messages(
            question,
            lang,
            passages,
        )

        messages.append({
            "role": "assistant",
            "content": answer,
        })

        return {"messages": messages}

    # -------------------------------------------------
    # 4. Construcción de C y D
    # -------------------------------------------------

    train_c = []
    train_d = []

    for record in qa_train:
        gold = by_id[record["id"]]
        lang = record["lang"]
        question = record["question"]

        citation = f"({gold['law']}, ст. {gold['number']})"

        answer_c = record["answer"].replace(
            "[[CIT]]",
            citation,
        )

        train_c.append(
            make_message(
                question,
                lang,
                None,
                answer_c,
            )
        )

        # 65% de todos los ejemplos D: contexto correcto.
        # 20%: contexto sin el artículo que responde.
        if rng.random() < 65 / 85:
            passages = contexts(gold, True)

            position = next(
                i
                for i, passage in enumerate(passages, start=1)
                if passage["id"] == gold["id"]
            )

            answer_d = record["answer"].replace(
                "[[CIT]]",
                f"[{position}]",
            )

        else:
            passages = contexts(gold, False)
            answer_d = (
                f"{ABSTAIN_MARKER} {ABSTAIN_TEXT[lang]}"
            )

        train_d.append(
            make_message(
                question,
                lang,
                passages,
                answer_d,
            )
        )

    # OOS representa el 15% aproximado de C y D.
    oos_count = round(len(qa_train) * 15 / 85)

    if oos_count > 0:
        selected_oos = [
            oos_train[i % len(oos_train)]
            for i in range(oos_count)
        ]

        for record in selected_oos:
            lang = record["lang"]
            question = record["question"]

            abstention = (
                f"{ABSTAIN_MARKER} {ABSTAIN_TEXT[lang]}"
            )

            train_c.append(
                make_message(
                    question,
                    lang,
                    None,
                    abstention,
                )
            )

            passages = rng.sample(
                articles,
                min(3, len(articles)),
            )

            train_d.append(
                make_message(
                    question,
                    lang,
                    passages,
                    abstention,
                )
            )

    # -------------------------------------------------
    # 5. Dataset de evaluación
    # -------------------------------------------------

    test = []

    for record in qa_test:
        gold = by_id[record["id"]]

        base = {
            "language": record["lang"],
            "question": record["question"],
            "gold_law": gold["law"],
            "gold_number": gold["number"],
            "gold_article_id": gold["id"],
        }

        test.append({
            **base,
            "type": "grounded",
        })

        test.append({
            **base,
            "type": "removed",
        })

    for record in oos_test:
        test.append({
            "type": "oos",
            "language": record["lang"],
            "question": record["question"],
        })

    rng.shuffle(train_c)
    rng.shuffle(train_d)
    rng.shuffle(test)

    # -------------------------------------------------
    # 6. Guardar resultados
    # -------------------------------------------------

    save_jsonl(output / "train_C.jsonl", train_c)
    save_jsonl(output / "train_D.jsonl", train_d)
    save_jsonl(output / "test.jsonl", test)

    print("\n========== RESULTADOS ==========")
    print("QA train:", len(qa_train))
    print("QA test:", len(qa_test))
    print("OOS train:", len(oos_train))
    print("OOS test:", len(oos_test))
    print("Train C:", len(train_c))
    print("Train D:", len(train_d))
    print("Test:", len(test))

    print("\nDistribución D:")
    print(
        "Contexto correcto: aproximadamente 65% del total."
    )
    print(
        "Contexto sin respuesta: aproximadamente 20% del total."
    )
    print(
        "Fuera de tema: aproximadamente 15% del total."
    )

    print("\nArchivos guardados en:", output)
    print("Generación finalizada.")


if __name__ == "__main__":
    main()
