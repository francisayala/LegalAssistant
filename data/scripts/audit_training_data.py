
import json
import re
from pathlib import Path
from collections import Counter

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data" / "datasets"
REPORT = DATA / "training_audit_report.txt"

FILES = [
    "test.jsonl",
    "train_C.jsonl",
    "train_D.jsonl",
    "qa_raw_stub.jsonl",
    "oos_raw_stub.jsonl",
]

ARTICLE_PATTERN = re.compile(
    r"(109|114|115)\s*[-–—]\s*ФЗ\s*"
    r"(?:ст\.?|статья|article|art\.?)?\s*"
    r"(\d+(?:\.\d+)*)",
    re.IGNORECASE,
)

LANG_TAG = re.compile(r"^\s*\[(es|en|ru)\]\s*", re.I)


def load_jsonl(filename):
    path = DATA / filename
    if not path.exists():
        return []

    records = []
    with path.open(encoding="utf-8") as file:
        for line_number, line in enumerate(file, 1):
            if not line.strip():
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError as error:
                print(f"[JSON ERROR] {filename}:{line_number}: {error}")

    return records


def normalize(text):
    text = LANG_TAG.sub("", str(text))
    text = text.lower().replace("ё", "е")
    text = re.sub(r"[^\w]+", " ", text, flags=re.UNICODE)
    return " ".join(text.split())


def article_keys(text):
    return {
        f"{match.group(1)}-ФЗ-{match.group(2)}"
        for match in ARTICLE_PATTERN.finditer(str(text))
    }


def get_messages(record):
    return record.get("messages", [])


def get_message(messages, role):
    return next(
        (m.get("content", "") for m in messages if m.get("role") == role),
        "",
    )


def detect_language(text):
    text = str(text)
    cyrillic = len(re.findall(r"[А-Яа-яЁё]", text))
    latin = len(re.findall(r"[A-Za-z]", text))

    if cyrillic > latin * 1.5:
        return "ru"
    if latin > cyrillic * 1.5:
        return "latin"
    return "mixed/unclear"


def audit_training(filename, test_questions):
    records = load_jsonl(filename)
    issues = []
    questions = []

    for index, record in enumerate(records, 1):
        messages = get_messages(record)
        user = get_message(messages, "user")
        assistant = get_message(messages, "assistant")

        if not user.strip():
            issues.append(f"Registro {index}: mensaje de usuario vacío")
            continue

        if not assistant.strip():
            issues.append(f"Registro {index}: respuesta vacía")
            continue

        question = user.rsplit("Question:", 1)[-1] if "Question:" in user else user
        question_norm = normalize(question)
        questions.append(question_norm)

        if question_norm in test_questions:
            issues.append(
                f"Registro {index}: posible pregunta duplicada en test: {question.strip()}"
            )

        if len(assistant.strip()) < 25:
            issues.append(f"Registro {index}: respuesta demasiado corta")

        if assistant.rstrip().endswith(("...", "…", "[TRUNCATED]")):
            issues.append(f"Registro {index}: posible respuesta truncada")

        if "[SIN_BASE_LEGAL]" in assistant:
            continue

        if filename == "train_D.jsonl":
            context = user.rsplit("Question:", 1)[0] if "Question:" in user else ""
            requested = article_keys(question)
            available = article_keys(context)

            if requested and not requested.intersection(available):
                issues.append(
                    f"Registro {index}: artículo solicitado no aparece en contexto. "
                    f"Solicitado={sorted(requested)}; contexto={sorted(available)}"
                )

        lang_match = LANG_TAG.search(question)
        if lang_match:
            expected = lang_match.group(1).lower()
            actual = detect_language(question)

            if expected == "ru" and actual == "latin":
                issues.append(
                    f"Registro {index}: pregunta etiquetada RU, pero parece estar en alfabeto latino"
                )

        if detect_language(assistant) == "mixed/unclear":
            issues.append(
                f"Registro {index}: idioma de respuesta mixto o difícil de identificar"
            )

    duplicates = [
        question
        for question, count in Counter(questions).items()
        if count > 1
    ]

    return {
        "total": len(records),
        "issues": issues,
        "duplicates": duplicates,
    }


def main():
    print("\n=== ASISTENTELEGAL: TRAINING DATA AUDIT ===\n")

    test_records = load_jsonl("test.jsonl")
    test_questions = set()

    for record in test_records:
        question = record.get("question", "")
        test_questions.add(normalize(question))

    # Detectar equivalencias por artículo aunque el idioma sea diferente.
    test_articles = set()
    for record in test_records:
        test_articles.update(article_keys(record.get("question", "")))

    results = []

    for filename in ("train_C.jsonl", "train_D.jsonl"):
        result = audit_training(filename, test_questions)
        results.append((filename, result))

    lines = [
        "ASISTENTELEGAL - TRAINING DATA AUDIT",
        "=" * 50,
        f"Test records: {len(test_records)}",
        f"Artículos identificados en test: {len(test_articles)}",
        "",
    ]

    for filename, result in results:
        lines.extend([
            f"\n{filename}",
            "-" * 40,
            f"Registros: {result['total']}",
            f"Problemas detectados: {len(result['issues'])}",
            f"Preguntas duplicadas dentro del archivo: {len(result['duplicates'])}",
            "",
        ])

        if result["issues"]:
            lines.append("OBSERVACIONES:")
            lines.extend(f"- {issue}" for issue in result["issues"])
        else:
            lines.append("No se detectaron problemas mediante estas comprobaciones.")

        if result["duplicates"]:
            lines.append("\nDUPLICADOS:")
            lines.extend(f"- {question}" for question in result["duplicates"])

    # Comprobar solapamiento de artículos entre train y test.
    for filename in ("train_C.jsonl", "train_D.jsonl"):
        train_articles = set()
        for record in load_jsonl(filename):
            for message in get_messages(record):
                train_articles.update(article_keys(message.get("content", "")))

        overlap = train_articles.intersection(test_articles)
        lines.extend([
            "",
            f"Artículos compartidos entre {filename} y test:",
            ", ".join(sorted(overlap)) if overlap else "Ninguno detectado",
        ])

    REPORT.write_text("\n".join(lines), encoding="utf-8")

    print("\n".join(lines))
    print(f"\n[OK] Informe guardado en: {REPORT}")
    print("\nNOTA: las comprobaciones son heurísticas. "
          "Una observación no demuestra por sí sola que un ejemplo sea incorrecto.")
    print("No se modificó ningún dataset.")


if __name__ == "__main__":
    main()
