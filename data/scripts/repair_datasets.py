
import json
import re
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data" / "datasets"

FILES = [
    "test.jsonl",
    "train_C.jsonl",
    "train_D.jsonl",
    "qa_raw_stub.jsonl",
    "oos_raw_stub.jsonl",
]

def translate_question(question, language):
    """Translate the synthetic question templates without changing legal IDs."""

    match = re.search(
        r"(115-ФЗ|109-ФЗ|114-ФЗ)\s*(?:Ст\.|Art\.|Article|artículo|ст\.)\s*([\d.]+)",
        question,
        re.IGNORECASE,
    )

    if match:
        law, number = match.groups()

        if language == "en":
            return f"What does {law} Article {number} establish?"
        if language == "ru":
            return f"Что устанавливает {law}, ст. {number}?"
        return f"¿Qué establece el artículo {number} de la ley {law}?"

    if "pizza 14" in question.lower():
        if language == "en":
            return "How do you make a pizza 14?"
        if language == "ru":
            return "Как приготовить пиццу 14?"
        return "¿Cómo se hace una pizza 14?"

    return question


def get_language(record):
    return record.get("language", record.get("lang", "es"))


def update_tagged_question(question, language):
    """Preserve the language marker and translate the question itself."""
    question = re.sub(
        r"^\[(?:es|en|ru)\]\s*",
        "",
        question.strip(),
        flags=re.IGNORECASE,
    )
    return f"[{language}] {translate_question(question, language)}"


def process_test(records):
    for record in records:
        lang = get_language(record)
        record["question"] = update_tagged_question(
            record["question"], lang
        )
    return records


def process_raw(records):
    for record in records:
        lang = get_language(record)
        record["question"] = update_tagged_question(
            record["question"], lang
        )
    return records


def process_training(records):
    cleaned = []

    for record in records:
        messages = record.get("messages", [])
        user_message = next(
            (m for m in messages if m.get("role") == "user"),
            None,
        )

        if user_message is None:
            cleaned.append(record)
            continue

        content = user_message.get("content", "")

        # The synthetic pizza example remains in the test set,
        # but must not occur in either training set.
        if "pizza 14" in content.lower():
            continue

        # Find the language marker in the actual question.
        matches = re.findall(r"\[(es|en|ru)\]", content, re.IGNORECASE)
        if not matches:
            cleaned.append(record)
            continue

        lang = matches[-1].lower()

        # Train C: the user message is just the question.
        if "Question:" not in content:
            user_message["content"] = update_tagged_question(
                content, lang
            )

        # Train D: preserve the retrieved context and translate
        # only the final question after "Question:".
        else:
            before, question = content.rsplit("Question:", 1)
            translated = update_tagged_question(question, lang)
            user_message["content"] = before + "Question: " + translated

        cleaned.append(record)

    return cleaned


def read_jsonl(path):
    with path.open(encoding="utf-8") as file:
        return [json.loads(line) for line in file if line.strip()]


def write_jsonl(path, records):
    temp = path.with_suffix(path.suffix + ".tmp")

    with temp.open("w", encoding="utf-8") as file:
        for record in records:
            file.write(json.dumps(record, ensure_ascii=False) + "\n")

    temp.replace(path)


def main():
    print("=== ASISTENTELEGAL DATASET REPAIR ===")

    for filename in FILES:
        path = DATA / filename

        if not path.exists():
            print(f"[SKIP] {filename}: no existe")
            continue

        records = read_jsonl(path)

        # Keep an original backup before changing anything.
        backup = path.with_suffix(path.suffix + ".bak")
        if not backup.exists():
            shutil.copy2(path, backup)

        if filename == "test.jsonl":
            repaired = process_test(records)
        elif filename in ("train_C.jsonl", "train_D.jsonl"):
            repaired = process_training(records)
        else:
            repaired = process_raw(records)

        write_jsonl(path, repaired)

        removed = len(records) - len(repaired)

        print(
            f"[OK] {filename}: "
            f"{len(records)} -> {len(repaired)} registros "
            f"(eliminados: {removed})"
        )

    print("\nReparación terminada.")
    print("Copias originales guardadas como archivos .bak")


if __name__ == "__main__":
    main()
