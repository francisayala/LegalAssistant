"""Generador de datasets jurídicos para AsistenteLegal.

C: modelo ajustado sin contexto RAG.
D: modelo ajustado con contexto RAG, distractores y abstención.

Distribución objetivo de D:
    65% contexto correcto
    20% contexto sin respuesta
    15% preguntas fuera de tema

La separación train/test se realiza por artículo y se conserva
en un manifiesto persistente.

Los archivos JSONL se guardan incrementalmente y permiten
reanudar la generación después de una interrupción.
"""

import argparse
import hashlib
import json
import os
import random
import re
import shutil
import sys
import tempfile
import unicodedata

from datetime import datetime, timezone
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

MIN_OOS_PER_LANGUAGE = 20
TARGET_OOS_PER_LANGUAGE = 30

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


# ============================================================
# UTILIDADES GENERALES
# ============================================================

def utc_now():
    return datetime.now(timezone.utc).isoformat()


def normalize(text):
    """Normalización para detectar duplicados."""
    text = unicodedata.normalize("NFKC", str(text).lower())
    text = re.sub(r"[^\w\s]", " ", text)
    return " ".join(text.split())


def article_key(doc):
    return str(doc["id"])


def atomic_write_text(path, content, backup_dir=None):
    """Escritura atómica: el archivo anterior no se reemplaza
    hasta que el nuevo contenido esté completamente escrito.
    """

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    if backup_dir is not None and path.exists():
        backup_dir = Path(backup_dir)
        backup_dir.mkdir(parents=True, exist_ok=True)

        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")

        backup_path = backup_dir / (
            f"{path.stem}_{timestamp}{path.suffix}"
        )

        shutil.copy2(path, backup_path)

    fd, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.",
        suffix=".tmp",
        dir=str(path.parent),
    )

    temporary_path = Path(temporary_name)

    try:
        with os.fdopen(fd, "w", encoding="utf-8") as file:
            file.write(content)
            file.flush()
            os.fsync(file.fileno())

        os.replace(temporary_path, path)

    except Exception:
        temporary_path.unlink(missing_ok=True)
        raise


def append_jsonl(path, record):
    """Añade un registro JSONL y sincroniza la escritura."""

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    serialized = json.dumps(
        record,
        ensure_ascii=False,
        allow_nan=False,
    )

    with open(path, "a", encoding="utf-8") as file:
        file.write(serialized + "\n")
        file.flush()
        os.fsync(file.fileno())


def save_jsonl_atomic(path, records, backup_dir=None):
    """Guarda un JSONL completo mediante escritura atómica."""

    content = "".join(
        json.dumps(
            record,
            ensure_ascii=False,
            allow_nan=False,
        ) + "\n"
        for record in records
    )

    atomic_write_text(
        path,
        content,
        backup_dir=backup_dir,
    )


def save_json_atomic(path, data, backup_dir=None):
    content = json.dumps(
        data,
        ensure_ascii=False,
        indent=2,
    )

    atomic_write_text(
        path,
        content + "\n",
        backup_dir=backup_dir,
    )


def load_json(path):
    path = Path(path)

    if not path.exists():
        return None

    with open(path, encoding="utf-8") as file:
        return json.load(file)


def load_jsonl(path, repair=True):
    """Carga JSONL y recupera líneas corruptas.

    Las líneas válidas se conservan.
    Las líneas inválidas se guardan en un archivo .corrupt.
    El JSONL original se repara mediante escritura atómica.
    """

    path = Path(path)

    if not path.exists():
        return []

    records = []
    corrupt_lines = []

    with open(path, encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):

            if not line.strip():
                continue

            try:
                record = json.loads(line)

                if not isinstance(record, dict):
                    raise ValueError(
                        "El registro JSONL no es un objeto."
                    )

                records.append(record)

            except Exception as exc:
                corrupt_lines.append({
                    "line": line_number,
                    "error": str(exc),
                    "content": line.rstrip("\n"),
                })

    if corrupt_lines:
        print(
            f"[WARN] {path.name}: "
            f"{len(corrupt_lines)} líneas corruptas."
        )

        corrupt_path = path.with_suffix(
            path.suffix + ".corrupt"
        )

        for item in corrupt_lines:
            append_jsonl(corrupt_path, item)

        if repair:
            save_jsonl_atomic(path, records)

            print(
                f"[RECOVERY] {path.name}: "
                f"{len(records)} registros válidos conservados."
            )

    return records


def language_check(text, lang):
    """Comprobación básica del alfabeto predominante."""

    letters = [
        char
        for char in text
        if char.isalpha()
    ]

    if not letters:
        raise ValueError("No se detectó texto alfabético.")

    latin = 0
    cyrillic = 0

    for char in letters:
        name = unicodedata.name(char, "")

        if "LATIN" in name:
            latin += 1

        if "CYRILLIC" in name:
            cyrillic += 1

    if lang == "ru":
        if cyrillic / len(letters) < 0.60:
            raise ValueError(
                "El texto no parece estar suficientemente en ruso."
            )

    elif lang in ("es", "en"):
        if latin / len(letters) < 0.60:
            raise ValueError(
                "El texto no parece estar suficientemente en alfabeto latino."
            )


# ============================================================
# PARSEO Y GENERACIÓN QWEN
# ============================================================

def parse_json(text, expected_type):
    """Extrae JSON aunque el modelo añada texto alrededor."""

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
            result, _ = decoder.raw_decode(
                text[match.start():]
            )

            if isinstance(result, expected_type):
                return result

        except json.JSONDecodeError:
            continue

    raise ValueError(
        "No se pudo extraer el JSON generado por Qwen."
    )


def generate_qwen(
    model,
    tokenizer,
    messages,
    max_new_tokens=450,
):
    """Genera texto utilizando un modelo Qwen ya cargado."""

    import torch

    prompt = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )

    inputs = tokenizer(
        prompt,
        return_tensors="pt",
    ).to(model.device)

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

    generated = output[0][
        inputs["input_ids"].shape[-1]:
    ]

    return tokenizer.decode(
        generated,
        skip_special_tokens=True,
    ).strip()


def clean_qa(question, answer, lang):
    """Valida pregunta y respuesta sin destruir la posición
    original de los marcadores de cita.
    """

    question = re.sub(
        r"\[\[CIT\]\]",
        "",
        question,
    ).strip()

    answer = answer.strip()

    if not question or not answer:
        raise ValueError(
            "Pregunta o respuesta vacía."
        )

    if "[[CIT]]" not in answer:
        raise ValueError(
            "La respuesta no contiene el marcador [[CIT]]."
        )

    # Eliminar marcadores duplicados consecutivos,
    # pero conservar su posición respecto a las afirmaciones.
    answer = re.sub(
        r"(?:\s*\[\[CIT\]\]\s*){2,}",
        " [[CIT]] ",
        answer,
    )

    if len(answer.split()) > 110:
        raise ValueError(
            "Respuesta demasiado larga."
        )

    language_check(question + " " + answer, lang)

    return question, answer


def gen_qa(
    task,
    stub,
    model=None,
    tokenizer=None,
    error_path=None,
):
    """Genera y valida una pregunta/respuesta jurídica."""

    doc, k, lang = task

    if stub:
        return {
            "question": (
                f"¿Qué establece {doc['law']} "
                f"{doc['article']}?"
            ),
            "answer": (
                f"Según la norma [[CIT]] "
                f"se regula: {doc.get('title', '')}."
            ),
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

            if (
                not isinstance(question, str)
                or not isinstance(answer, str)
            ):
                raise ValueError(
                    "Question y answer deben ser cadenas."
                )

            question, answer = clean_qa(
                question,
                answer,
                lang,
            )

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
                        "timestamp": utc_now(),
                    },
                )

    return None


# ============================================================
# GENERACIÓN OOS
# ============================================================

def generate_oos(
    lang,
    stub,
    model=None,
    tokenizer=None,
):
    """Genera preguntas fuera del tema de migración."""

    if stub:
        return [
            {
                "lang": lang,
                "question": (
                    f"¿Cómo se prepara una receta "
                    f"de pizza número {i}?"
                ),
            }
            for i in range(1, TARGET_OOS_PER_LANGUAGE + 1)
        ]

    prompt = OOS_PROMPT.format(
        lang=LANG_FULL[lang]
    )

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

                if not question or not key or key in seen:
                    continue

                language_check(question, lang)

                seen.add(key)

                cleaned.append({
                    "lang": lang,
                    "question": question,
                })

            if len(cleaned) >= MIN_OOS_PER_LANGUAGE:
                return cleaned[:TARGET_OOS_PER_LANGUAGE]

            print(
                f"[WARN] OOS insuficientes en {lang}: "
                f"{len(cleaned)} preguntas."
            )

        except Exception as exc:
            print(
                f"[WARN] OOS fallido: idioma={lang} "
                f"intento={attempt + 1}/3: {exc}"
            )

    raise RuntimeError(
        f"No fue posible generar al menos "
        f"{MIN_OOS_PER_LANGUAGE} preguntas OOS en {lang}."
    )


def recover_oos(
    oos_path,
    stub,
    model=None,
    tokenizer=None,
):
    """Recupera OOS por idioma y guarda cada lote inmediatamente."""

    records = load_jsonl(oos_path)

    for lang in LANGS:

        existing = {
            normalize(record["question"])
            for record in records
            if record.get("lang") == lang
            and isinstance(record.get("question"), str)
        }

        if len(existing) >= MIN_OOS_PER_LANGUAGE:
            print(
                f"[OOS] {lang}: "
                f"{len(existing)} preguntas ya disponibles."
            )
            continue

        print(
            f"\n[OOS] Generando preguntas en {lang}..."
        )

        generated = generate_oos(
            lang,
            stub,
            model,
            tokenizer,
        )

        added = 0

        for record in generated:

            key = normalize(record["question"])

            if not key or key in existing:
                continue

            append_jsonl(oos_path, record)

            records.append(record)
            existing.add(key)
            added += 1

        print(
            f"[OOS] {lang}: "
            f"{added} nuevas preguntas guardadas."
        )

        if len(existing) < MIN_OOS_PER_LANGUAGE:
            raise RuntimeError(
                f"OOS insuficientes después de guardar {lang}."
            )

    # Deduplicación global por idioma.
    unique = {}

    for record in records:

        lang = record.get("lang")
        question = record.get("question")

        if lang not in LANGS or not isinstance(question, str):
            continue

        key = (lang, normalize(question))

        if key not in unique:
            unique[key] = record

    records = list(unique.values())

    # Verificación de cobertura de idiomas.
    for lang in LANGS:
        count = sum(
            1 for record in records
            if record["lang"] == lang
        )

        if count < MIN_OOS_PER_LANGUAGE:
            raise RuntimeError(
                f"Solo hay {count} preguntas OOS en {lang}."
            )

    return records


# ============================================================
# MODELO
# ============================================================

def load_model():
    """Carga Qwen 7B cuantizado en 4 bits."""

    import torch

    from transformers import (
        AutoTokenizer,
        AutoModelForCausalLM,
        BitsAndBytesConfig,
    )

    if not torch.cuda.is_available():
        raise RuntimeError(
            "No se detectó una GPU CUDA. "
            "Utiliza Colab con GPU o ejecuta --stub."
        )

    model_name = "Qwen/Qwen2.5-7B-Instruct"

    major, minor = torch.cuda.get_device_capability(0)

    dtype = (
        torch.bfloat16
        if major >= 8
        else torch.float16
    )

    quantization = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=dtype,
        bnb_4bit_use_double_quant=True,
    )

    tokenizer = AutoTokenizer.from_pretrained(
        model_name
    )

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


# ============================================================
# CORPUS Y PARTICIÓN TRAIN / TEST
# ============================================================

def load_latest_articles(retriever):
    """Selecciona la versión más reciente de cada artículo."""

    latest = {}

    for doc in retriever.docs:

        key = (
            doc["law"],
            doc["number"],
        )

        current = latest.get(key)

        if current is None:
            latest[key] = doc
            continue

        current_date = str(
            current.get("version_date", "")
        )

        new_date = str(
            doc.get("version_date", "")
        )

        if new_date > current_date:
            latest[key] = doc

    return sorted(
        latest.values(),
        key=lambda doc: (
            str(doc["law"]),
            str(doc["number"]),
            str(doc["id"]),
        ),
    )


def corpus_fingerprint(articles):
    """Huella de los artículos para detectar cambios en el corpus."""

    values = sorted(
        str(doc["id"])
        for doc in articles
    )

    payload = "\n".join(values).encode("utf-8")

    return hashlib.sha256(payload).hexdigest()


def create_or_load_split(
    articles,
    manifest_path,
    n_articles,
    seed,
    rebuild=False,
):
    """Conserva una partición reproducible y persistente."""

    by_id = {
        str(doc["id"]): doc
        for doc in articles
    }

    fingerprint = corpus_fingerprint(articles)

    manifest = None if rebuild else load_json(
        manifest_path
    )

    if manifest is not None:

        if manifest.get("corpus_fingerprint") != fingerprint:
            raise RuntimeError(
                "El corpus cambió desde la partición anterior. "
                "No se modificará automáticamente train/test. "
                "Revisa el corpus antes de usar --rebuild-split."
            )

        train_ids = manifest.get("train_ids", [])
        test_ids = manifest.get("test_ids", [])

        if (
            any(item not in by_id for item in train_ids)
            or any(item not in by_id for item in test_ids)
        ):
            raise RuntimeError(
                "El manifiesto contiene artículos inexistentes."
            )

        if set(train_ids) & set(test_ids):
            raise RuntimeError(
                "Fuga de artículos entre train y test."
            )

        if len(train_ids) != len(set(train_ids)):
            raise RuntimeError(
                "El manifiesto contiene IDs duplicados."
            )

        if len(test_ids) != len(set(test_ids)):
            raise RuntimeError(
                "El manifiesto contiene IDs duplicados."
            )

        print(
            "[SPLIT] Partición anterior recuperada."
        )

        return (
            [by_id[item] for item in train_ids],
            [by_id[item] for item in test_ids],
            manifest,
        )

    if len(articles) < 2:
        raise RuntimeError(
            "No hay suficientes artículos en el corpus."
        )

    rng = random.Random(seed)

    shuffled = list(articles)
    rng.shuffle(shuffled)

    n_test = max(
        1,
        round(len(shuffled) * 0.10),
    )

    test_articles = shuffled[:n_test]

    train_articles = shuffled[n_test:][:n_articles]

    if not train_articles or not test_articles:
        raise RuntimeError(
            "La partición train/test está vacía."
        )

    manifest = {
        "created_at": utc_now(),
        "seed": seed,
        "n_articles_requested": n_articles,
        "corpus_fingerprint": fingerprint,
        "total_articles": len(articles),
        "train_ids": [
            str(doc["id"])
            for doc in train_articles
        ],
        "test_ids": [
            str(doc["id"])
            for doc in test_articles
        ],
    }

    save_json_atomic(
        manifest_path,
        manifest,
    )

    print(
        "[SPLIT] Nueva partición creada y guardada."
    )

    return train_articles, test_articles, manifest


# ============================================================
# CACHÉ QA
# ============================================================

def valid_cached_qa(record):
    required = (
        "id",
        "k",
        "lang",
        "question",
        "answer",
    )

    if not all(key in record for key in required):
        return False

    if record["lang"] not in LANGS:
        return False

    if not isinstance(record["question"], str):
        return False

    if not isinstance(record["answer"], str):
        return False

    if not record["question"].strip():
        return False

    if "[[CIT]]" not in record["answer"]:
        return False
    
    if not isinstance(record["k"], int) or record["k"] < 0:
        return False

    return True


def load_qa_cache(raw_path):
    """Carga y deduplica la caché QA."""

    records = load_jsonl(raw_path)

    cache = {}

    for record in records:

        if not valid_cached_qa(record):
            continue

        key = (
            str(record["id"]),
            int(record["k"]),
            record["lang"],
        )

        # Conservamos el primer registro válido.
        if key not in cache:
            cache[key] = record

    if len(cache) != len(records):
        print(
            f"[CACHE] Registros válidos únicos: {len(cache)} "
            f"/ registros leídos: {len(records)}."
        )

    return cache


def generate_qa_incremental(
    tasks,
    raw_path,
    error_path,
    stub,
    model=None,
    tokenizer=None,
):
    """Generación incremental de QA con recuperación."""

    cache = load_qa_cache(raw_path)

    pending = []

    for task in tasks:

        doc, k, lang = task

        key = (
            str(doc["id"]),
            k,
            lang,
        )

        if key not in cache:
            pending.append(task)

    print(
        "\nPares QA pendientes:",
        len(pending),
    )

    print(
        "Pares QA recuperados:",
        len(cache),
    )

    successful = 0
    failed = 0

    for index, task in enumerate(pending, start=1):

        doc, k, lang = task

        key = (
            str(doc["id"]),
            k,
            lang,
        )

        if key in cache:
            continue

        qa = gen_qa(
            task,
            stub,
            model,
            tokenizer,
            error_path=error_path,
        )

        if qa:

            record = {
                "id": str(doc["id"]),
                "k": k,
                "lang": lang,
                **qa,
            }

            # Primero se escribe en disco.
            append_jsonl(raw_path, record)

            # Después se actualiza la caché.
            cache[key] = record

            successful += 1

        else:
            failed += 1

        if index % 10 == 0 or index == len(pending):

            print(
                f"QA procesados: {index}/{len(pending)} | "
                f"Nuevos válidos: {successful} | "
                f"Fallidos: {failed} | "
                f"Total en caché: {len(cache)}"
            )

    return cache, successful, failed


# ============================================================
# CONSTRUCCIÓN DE DATASETS
# ============================================================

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

    return {
        "messages": messages,
    }


def replace_citations(answer, replacement):
    """Sustituye cada marcador manteniendo su posición."""

    if "[[CIT]]" not in answer:
        raise ValueError(
            "No se puede reemplazar una respuesta sin [[CIT]]."
        )

    return answer.replace(
        "[[CIT]]",
        replacement,
    )


def split_oos(oos, seed):
    """Divide OOS por idioma de forma reproducible."""

    rng = random.Random(seed)

    train = []
    test = []

    for lang in LANGS:

        language_records = [
            record
            for record in oos
            if record["lang"] == lang
        ]

        language_records.sort(
            key=lambda record: normalize(
                record["question"]
            )
        )

        rng.shuffle(language_records)

        cut = int(len(language_records) * 0.85)

        if cut <= 0 or cut >= len(language_records):
            raise RuntimeError(
                f"No se puede dividir OOS correctamente en {lang}."
            )

        train.extend(language_records[:cut])
        test.extend(language_records[cut:])

    return train, test


def build_datasets(
    retriever,
    articles,
    train_articles,
    test_articles,
    qa_train,
    qa_test,
    oos,
    seed,
):
    """Construye los datasets C, D y test."""

    rng = random.Random(seed)

    by_id = {
        str(doc["id"]): doc
        for doc in articles
    }

    train_ids = {
        str(doc["id"])
        for doc in train_articles
    }

    test_ids = {
        str(doc["id"])
        for doc in test_articles
    }

    if train_ids & test_ids:
        raise RuntimeError(
            "Se detectó fuga entre artículos train y test."
        )

    # Verificar que la caché corresponde a la partición.
    for record in qa_train:
        if str(record["id"]) not in train_ids:
            raise RuntimeError(
                "QA de test encontrado dentro de QA train."
            )

    for record in qa_test:
        if str(record["id"]) not in test_ids:
            raise RuntimeError(
                "QA de train encontrado dentro de QA test."
            )

    oos_train, oos_test = split_oos(
        oos,
        seed,
    )

    # --------------------------------------------------------
    # Contextos RAG
    # --------------------------------------------------------

    def contexts(gold, with_gold):

        near = retriever.search(
            gold["text"][:500],
            "9999-12-31",
            k=rng.randint(2, 4),
            exclude={
                (
                    gold["law"],
                    gold["number"],
                )
            },
        )

        # Evitar duplicados y excluir siempre el artículo
        # de referencia en los ejemplos sin respuesta.
        passages = []
        seen_ids = set()

        for passage in near:

            passage_id = str(passage["id"])

            if passage_id == str(gold["id"]):
                continue

            if passage_id in seen_ids:
                continue

            seen_ids.add(passage_id)
            passages.append(passage)

        if with_gold:
            passages.append(gold)

        rng.shuffle(passages)

        return passages

    # --------------------------------------------------------
    # Dataset C: sin contexto RAG
    # --------------------------------------------------------

    train_c = []

    for record in qa_train:

        answer_c = replace_citations(
            record["answer"],
            f"({by_id[str(record['id'])]['law']}, "
            f"ст. {by_id[str(record['id'])]['number']})",
        )

        train_c.append(
            make_message(
                record["question"],
                record["lang"],
                None,
                answer_c,
            )
        )

    # --------------------------------------------------------
    # Dataset D: distribución controlada
    # --------------------------------------------------------

    train_d = []

    grounded_records = list(qa_train)
    rng.shuffle(grounded_records)

    grounded_count = len(grounded_records)

    oos_count = round(
        grounded_count * 15 / 85
    )

    total_d = grounded_count + oos_count

    correct_count = round(
        total_d * 0.65
    )

    removed_count = grounded_count - correct_count

    if correct_count < 0 or removed_count < 0:
        raise RuntimeError(
            "No se pudo calcular la distribución D."
        )

    print("\n[D] Distribución calculada:")
    print("Grounded:", grounded_count)
    print("OOS:", oos_count)
    print("Contexto correcto:", correct_count)
    print("Contexto sin respuesta:", removed_count)

    for index, record in enumerate(grounded_records):

        gold = by_id[str(record["id"])]

        if index < correct_count:

            passages = contexts(
                gold,
                with_gold=True,
            )

            position = next(
                (
                    i
                    for i, passage in enumerate(
                        passages,
                        start=1,
                    )
                    if str(passage["id"]) == str(gold["id"])
                ),
                None,
            )

            if position is None:
                raise RuntimeError(
                    "El artículo correcto no aparece en el contexto."
                )

            answer_d = replace_citations(
                record["answer"],
                f"[{position}]",
            )

        else:

            passages = contexts(
                gold,
                with_gold=False,
            )

            if any(
                str(passage["id"]) == str(gold["id"])
                for passage in passages
            ):
                raise RuntimeError(
                    "El contexto sin respuesta contiene el artículo correcto."
                )

            answer_d = (
                f"{ABSTAIN_MARKER} "
                f"{ABSTAIN_TEXT[record['lang']]}"
            )

        train_d.append(
            make_message(
                record["question"],
                record["lang"],
                passages,
                answer_d,
            )
        )

    # --------------------------------------------------------
    # Preguntas OOS: 15% aproximado
    # --------------------------------------------------------

    if oos_count > 0:

        if not oos_train:
            raise RuntimeError(
                "No hay suficientes preguntas OOS para train."
            )

        if oos_count > len(oos_train):
            raise RuntimeError(
                "La cantidad de OOS requerida supera "
                "las preguntas disponibles."
            )

        selected_oos = rng.sample(
            oos_train,
            oos_count,
        )

        for record in selected_oos:

            lang = record["lang"]
            question = record["question"]

            abstention = (
                f"{ABSTAIN_MARKER} "
                f"{ABSTAIN_TEXT[lang]}"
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

    # --------------------------------------------------------
    # Dataset de evaluación
    # --------------------------------------------------------

    test = []

    for record in qa_test:

        gold = by_id[str(record["id"])]

        base = {
            "language": record["lang"],
            "question": record["question"],
            "gold_law": gold["law"],
            "gold_number": gold["number"],
            "gold_article_id": str(gold["id"]),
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

    # --------------------------------------------------------
    # Verificación de proporciones D
    # --------------------------------------------------------

    actual_correct = correct_count
    actual_removed = removed_count
    actual_oos = oos_count

    actual_total = (
        actual_correct
        + actual_removed
        + actual_oos
    )

    distribution = {
        "correct": actual_correct,
        "removed": actual_removed,
        "oos": actual_oos,
        "total": actual_total,
        "percentages": {
            "correct": round(
                actual_correct / actual_total * 100,
                2,
            ),
            "removed": round(
                actual_removed / actual_total * 100,
                2,
            ),
            "oos": round(
                actual_oos / actual_total * 100,
                2,
            ),
        },
    }

    if len(train_d) != actual_total:
        raise RuntimeError(
            "La cantidad de registros D no coincide "
            "con la distribución calculada."
        )

    return (
        train_c,
        train_d,
        test,
        distribution,
        oos_train,
        oos_test,
    )


# ============================================================
# VALIDACIÓN FINAL
# ============================================================

def validate_dataset(records, name):
    """Comprueba estructura y contenido del dataset."""

    if not records:
        raise RuntimeError(
            f"{name} está vacío."
        )

    for index, record in enumerate(records):

        if not isinstance(record, dict):
            raise RuntimeError(
                f"{name}: registro {index} inválido."
            )

        if name in ("train_C", "train_D"):

            messages = record.get("messages")

            if not isinstance(messages, list) or not messages:
                raise RuntimeError(
                    f"{name}: messages inválido en {index}."
                )

            if messages[-1].get("role") != "assistant":
                raise RuntimeError(
                    f"{name}: falta respuesta assistant en {index}."
                )

            if not messages[-1].get("content"):
                raise RuntimeError(
                    f"{name}: respuesta vacía en {index}."
                )

        elif name == "test":

            if record.get("type") not in (
                "grounded",
                "removed",
                "oos",
            ):
                raise RuntimeError(
                    f"Test: tipo inválido en registro {index}."
                )

            if not record.get("question"):
                raise RuntimeError(
                    f"Test: pregunta vacía en registro {index}."
                )

    print(
        f"[VALIDATION] {name}: "
        f"{len(records)} registros correctos."
    )


def validate_split(train_articles, test_articles):
    train_ids = {
        str(doc["id"])
        for doc in train_articles
    }

    test_ids = {
        str(doc["id"])
        for doc in test_articles
    }

    overlap = train_ids & test_ids

    if overlap:
        raise RuntimeError(
            f"Fuga train/test detectada: {sorted(overlap)}"
        )


# ============================================================
# MAIN
# ============================================================

def main(model=None, tokenizer=None):

    parser = argparse.ArgumentParser(
        description="Generador de datasets AsistenteLegal."
    )

    parser.add_argument(
        "--n-articles",
        type=int,
        default=300,
    )

    parser.add_argument(
        "--qa-per-article",
        type=int,
        default=2,
    )

    parser.add_argument(
        "--stub",
        action="store_true",
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=42,
    )

    parser.add_argument(
        "--output-dir",
        type=str,
        default=os.environ.get(
            "ASISTENTELEGAL_DATA_DIR",
            str(ROOT / "data" / "datasets"),
        ),
        help="Directorio persistente de salida.",
    )

    parser.add_argument(
        "--rebuild-split",
        action="store_true",
        help="Crea una partición train/test nueva.",
    )

    args = parser.parse_args()

    if args.n_articles < 1:
        raise ValueError(
            "--n-articles debe ser positivo."
        )

    if args.qa_per_article < 1:
        raise ValueError(
            "--qa-per-article debe ser positivo."
        )

    output = Path(args.output_dir).expanduser().resolve()

    output.mkdir(
        parents=True,
        exist_ok=True,
    )

    backups = output / "backups"
    manifests = output / "manifests"

    backups.mkdir(
        parents=True,
        exist_ok=True,
    )

    manifests.mkdir(
        parents=True,
        exist_ok=True,
    )

    if not args.stub and (
        model is None or tokenizer is None
    ):
        model, tokenizer = load_model()

    print("\n========== ASISTENTELEGAL DATA GENERATOR ==========")

    print("Modo:", "STUB" if args.stub else "QWEN")
    print("Directorio de salida:", output)
    print("Backup:", backups)
    print("Manifiestos:", manifests)

    # --------------------------------------------------------
    # 1. Cargar corpus
    # --------------------------------------------------------

    print("\nCargando corpus y retriever...")

    corpus_path = (
        ROOT
        / "data"
        / "processed"
        / "corpus.jsonl"
    )

    if not corpus_path.exists():
        raise FileNotFoundError(
            f"No se encontró el corpus: {corpus_path}"
        )

    retriever = Retriever(corpus_path)

    articles = load_latest_articles(
        retriever
    )

    if len(articles) < 2:
        raise RuntimeError(
            "No hay suficientes artículos en el corpus."
        )

    # --------------------------------------------------------
    # 2. Recuperar o crear partición
    # --------------------------------------------------------

    split_path = (
        manifests
        / "dataset_split.json"
    )

    train_articles, test_articles, split_manifest = (
        create_or_load_split(
            articles,
            split_path,
            args.n_articles,
            args.seed,
            rebuild=args.rebuild_split,
        )
    )

    validate_split(
        train_articles,
        test_articles,
    )

    print("\nArtículos totales:", len(articles))
    print("Artículos train:", len(train_articles))
    print("Artículos test:", len(test_articles))

    print(
        "Partición:",
        split_manifest["corpus_fingerprint"][:16],
    )

    # --------------------------------------------------------
    # 3. Generación QA incremental
    # --------------------------------------------------------

    raw_path = output / (
        "qa_raw_stub.jsonl"
        if args.stub
        else "qa_raw.jsonl"
    )

    error_path = (
        output
        / "qa_generation_errors.jsonl"
    )

    tasks = []

    for doc in train_articles + test_articles:

        for lang in LANGS:

            for k in range(args.qa_per_article):

                tasks.append((
                    doc,
                    k,
                    lang,
                ))

    cache, successful, failed = (
        generate_qa_incremental(
            tasks,
            raw_path,
            error_path,
            args.stub,
            model,
            tokenizer,
        )
    )

    print("\n[QA] Generación incremental terminada.")
    print("[QA] Nuevos registros:", successful)
    print("[QA] Tareas fallidas:", failed)
    print("[QA] Total acumulado:", len(cache))

    # --------------------------------------------------------
    # 4. Separar QA train/test
    # --------------------------------------------------------

    train_ids = {
        str(doc["id"])
        for doc in train_articles
    }

    test_ids = {
        str(doc["id"])
        for doc in test_articles
    }

    qa_train = [
        record
        for record in cache.values()
        if str(record["id"]) in train_ids
    ]

    qa_test = [
        record
        for record in cache.values()
        if str(record["id"]) in test_ids
    ]

    if not qa_train or not qa_test:
        raise RuntimeError(
            "No se generaron suficientes QA para train/test."
        )

    expected_train = (
        len(train_articles)
        * args.qa_per_article
        * len(LANGS)
    )

    expected_test = (
        len(test_articles)
        * args.qa_per_article
        * len(LANGS)
    )

    print("\nQA train:", len(qa_train), "/", expected_train)
    print("QA test:", len(qa_test), "/", expected_test)

    if failed > 0 or (
        len(qa_train) != expected_train
        or len(qa_test) != expected_test
    ):
        raise RuntimeError(
            "Hay QA pendientes o fallidos. "
            "Los registros válidos están guardados. "
            "Vuelve a ejecutar el generador para reanudar."
        )

    # --------------------------------------------------------
    # 5. Generación OOS incremental
    # --------------------------------------------------------

    oos_path = output / (
        "oos_raw_stub.jsonl"
        if args.stub
        else "oos_raw.jsonl"
    )

    oos = recover_oos(
        oos_path,
        args.stub,
        model,
        tokenizer,
    )

    # --------------------------------------------------------
    # 6. Construcción de C, D y test
    # --------------------------------------------------------

    print("\nConstruyendo datasets C, D y test...")

    (
        train_c,
        train_d,
        test,
        distribution,
        oos_train,
        oos_test,
    ) = build_datasets(
        retriever,
        articles,
        train_articles,
        test_articles,
        qa_train,
        qa_test,
        oos,
        args.seed,
    )

    # --------------------------------------------------------
    # 7. Validación
    # --------------------------------------------------------

    validate_dataset(
        train_c,
        "train_C",
    )

    validate_dataset(
        train_d,
        "train_D",
    )

    validate_dataset(
        test,
        "test",
    )

    # --------------------------------------------------------
    # 8. Guardado final con backups
    # --------------------------------------------------------

    print("\nGuardando datasets finales...")

    save_jsonl_atomic(
        output / "train_C.jsonl",
        train_c,
        backup_dir=backups,
    )

    save_jsonl_atomic(
        output / "train_D.jsonl",
        train_d,
        backup_dir=backups,
    )

    save_jsonl_atomic(
        output / "test.jsonl",
        test,
        backup_dir=backups,
    )

    # --------------------------------------------------------
    # 9. Manifiesto de generación
    # --------------------------------------------------------

    generation_manifest = {
        "generated_at": utc_now(),
        "mode": "stub" if args.stub else "qwen",
        "seed": args.seed,
        "qa_per_article": args.qa_per_article,
        "n_articles_requested": args.n_articles,
        "corpus_fingerprint": split_manifest[
            "corpus_fingerprint"
        ],
        "split_manifest": str(split_path),
        "counts": {
            "articles_total": len(articles),
            "articles_train": len(train_articles),
            "articles_test": len(test_articles),
            "qa_train": len(qa_train),
            "qa_test": len(qa_test),
            "oos_train": len(oos_train),
            "oos_test": len(oos_test),
            "train_C": len(train_c),
            "train_D": len(train_d),
            "test": len(test),
        },
        "distribution_D": distribution,
        "files": {
            "qa_raw": str(raw_path),
            "oos_raw": str(oos_path),
            "train_C": str(output / "train_C.jsonl"),
            "train_D": str(output / "train_D.jsonl"),
            "test": str(output / "test.jsonl"),
        },
    }

    save_json_atomic(
        manifests / "generation_manifest.json",
        generation_manifest,
        backup_dir=backups,
    )

    # --------------------------------------------------------
    # 10. Resultados
    # --------------------------------------------------------

    print("\n========== RESULTADOS ==========")

    print("QA train:", len(qa_train))
    print("QA test:", len(qa_test))
    print("OOS train:", len(oos_train))
    print("OOS test:", len(oos_test))

    print("Train C:", len(train_c))
    print("Train D:", len(train_d))
    print("Test:", len(test))

    print("\nDistribución D:")

    for category, percentage in (
        distribution["percentages"].items()
    ):
        print(
            f"{category}: {percentage}%"
        )

    print("\nArchivos guardados en:", output)

    print(
        "Manifiesto:",
        manifests / "generation_manifest.json",
    )

    print("\n[OK] Generación finalizada.")


if __name__ == "__main__":
    main()