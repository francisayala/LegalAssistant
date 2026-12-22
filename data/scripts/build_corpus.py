"""Texto de las leyes (data/raw/*.txt) -> data/processed/corpus.jsonl (un registro por artículo y versión).
Nombre de archivo: <ley>__<fecha de la redacción>.txt  p.ej. 115-FZ__2025-01-01.txt
Puedes poner varias redacciones de la misma ley (fechas distintas) para el filtro por fecha."""
import json, re, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
# Encabezado real: "Статья 20. Título" (punto tras el número). Evita falsos positivos como "Статья 5 настоящего..." o "Статья 5.1 настоящего..."
HEADER = re.compile(r"^\s*Статья\s+(\d+(?:\.\d+)*)\.\s+(\S.*)$")


def parse(path: Path):
    law_raw, version = path.stem.split("__")
    law = law_raw.upper().replace("-FZ", "-ФЗ")
    arts, cur = {}, None
    for line in path.read_text(encoding="utf-8").splitlines():
        m = HEADER.match(line)
        if m:
            cur = m.group(1)
            arts.setdefault(cur, {"title": m.group(2).strip(), "lines": []})
        elif re.match(r"^\s*(Глава|Раздел)\s+[IVXLC\d]+", line):
            continue
        elif cur and line.strip():
            arts[cur]["lines"].append(line.strip())
    for num, a in arts.items():
        text = "\n".join(a["lines"])
        if len(text) < 40 or "утратила силу" in (a["title"] + text[:120]).lower():
            continue
        yield {
            "id": f"{law_raw.upper()}-{num}@{version}", "law": law, "number": num,
            "article": f"Ст. {num}", "title": a["title"], "text": text, "version_date": version,
        }


def main():
    out = ROOT / "data/processed"; out.mkdir(parents=True, exist_ok=True)
    files = sorted((ROOT / "data/raw").glob("*__*.txt"))
    if not files:
        sys.exit("No hay archivos en data/raw con el formato 115-FZ__2025-01-01.txt")
    n = 0
    with open(out / "corpus.jsonl", "w", encoding="utf-8") as f:
        for p in files:
            k = 0
            for rec in parse(p):
                f.write(json.dumps(rec, ensure_ascii=False) + "\n"); n += 1; k += 1
            nums = [r["number"] for r in parse(p)]
            print(f"  {p.name}: {k} artículos\n    números: {', '.join(nums)}")
    print(f"{n} artículos escritos en {out/'corpus.jsonl'}")


if __name__ == "__main__":
    main()