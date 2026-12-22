
import json
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data" / "datasets"

FIXES = {
    "train_C.jsonl": {
        27: (
            "El artículo 31.2 regula el Registro de personas "
            "sujetas a control. Establece el registro de los "
            "ciudadanos extranjeros que no tienen fundamentos "
            "legales para permanecer o residir en la Federación "
            "de Rusia, así como las circunstancias que determinan "
            "su inclusión en dicho registro. "
            "(115-ФЗ, ст. 31.2)"
        ),
        31: (
            "Статья 31.2 регулирует реестр контролируемых лиц. "
            "Она устанавливает учет иностранных граждан, "
            "не имеющих законных оснований для пребывания "
            "или проживания в Российской Федерации, а также "
            "основания и сроки внесения сведений о них "
            "в этот реестр. (115-ФЗ, ст. 31.2)"
        ),
    },
    "train_D.jsonl": {
        31: (
            "Статья 31.2 регулирует реестр контролируемых лиц. "
            "В него вносятся сведения об иностранных гражданах, "
            "не имеющих законных оснований для пребывания "
            "или проживания в Российской Федерации. Статья также "
            "определяет основания и сроки внесения этих сведений "
            "в реестр. [3]"
        ),
        44: (
            "El artículo 31.2 regula el Registro de personas "
            "sujetas a control. En él se incluyen los datos de "
            "los ciudadanos extranjeros que carecen de fundamentos "
            "legales para permanecer o residir en la Federación "
            "de Rusia. También establece las circunstancias y los "
            "plazos para incorporar esos datos al registro. [5]"
        ),
    },
}


def main():
    print("=== ASISTENTELEGAL: RESPONSE REPAIR ===")

    for filename, fixes in FIXES.items():
        path = DATA / filename

        if not path.exists():
            raise FileNotFoundError(path)

        with path.open(encoding="utf-8") as file:
            records = [
                json.loads(line)
                for line in file
                if line.strip()
            ]

        for index in fixes:
            if index < 1 or index > len(records):
                raise ValueError(
                    f"{filename}: registro {index} fuera de rango"
                )

            messages = records[index - 1].get("messages", [])
            system = next(
                (m.get("content", "") for m in messages
                 if m.get("role") == "system"),
                "",
            )
            user = next(
                (m.get("content", "") for m in messages
                 if m.get("role") == "user"),
                "",
            )
            assistant = next(
                (m for m in messages if m.get("role") == "assistant"),
                None,
            )

            if assistant is None:
                raise ValueError(
                    f"{filename}: registro {index} sin respuesta assistant"
                )

            if "31.2" not in user or "115-ФЗ" not in user:
                raise ValueError(
                    f"{filename}: registro {index} no coincide "
                    "con el artículo esperado. No se modificó."
                )

            expected_language = (
                "russian" if index == 31 and filename == "train_C.jsonl"
                or index == 31 and filename == "train_D.jsonl"
                else "spanish"
            )

            if expected_language not in system.lower():
                raise ValueError(
                    f"{filename}: instrucción de idioma inesperada "
                    f"en registro {index}. No se modificó."
                )

        backup = path.with_suffix(path.suffix + ".pre_language_fix.bak")

        if not backup.exists():
            shutil.copy2(path, backup)

        for index, answer in fixes.items():
            assistant = next(
                m for m in records[index - 1]["messages"]
                if m.get("role") == "assistant"
            )
            assistant["content"] = answer

        temp = path.with_suffix(path.suffix + ".tmp")

        with temp.open("w", encoding="utf-8") as file:
            for record in records:
                file.write(
                    json.dumps(record, ensure_ascii=False) + "\n"
                )

        temp.replace(path)

        print(
            f"[OK] {filename}: "
            f"{len(fixes)} respuestas corregidas; "
            f"{len(records)} registros conservados."
        )

    print("\n[OK] Reparación terminada.")
    print("Los originales se conservaron en archivos .bak.")
    print("No se modificaron preguntas ni contextos.")


if __name__ == "__main__":
    main()
