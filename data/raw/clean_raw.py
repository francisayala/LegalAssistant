#!/usr/bin/env python3
"""Quita el ruido de impresión del navegador de los .txt de data/raw/.

Elimina solo líneas que son *enteramente* ruido:
  - fecha y hora de impresión:   12/22/26, 9:24 AM
  - contador de página:          123/149
  - URL suelta en una línea:     https://www.consultant.ru/...

Es idempotente (puedes ejecutarlo varias veces) y guarda una copia .bak
del original la primera vez. Después hay que regenerar corpus e índice:

    python data/scripts/clean_raw.py
    python data/scripts/build_corpus.py
    python data/scripts/build_index.py
"""
import re
import shutil
import sys
from collections import Counter
from pathlib import Path

PATTERNS = {
    "fecha/hora de impresión": re.compile(
        r"^\s*\d{1,2}/\d{1,2}/\d{2,4},?\s+\d{1,2}:\d{2}(:\d{2})?\s*([AaPp][Mm])?\s*$"
    ),
    "contador de página": re.compile(r"^\s*\d{1,4}\s*/\s*\d{1,4}\s*$"),
    "URL suelta": re.compile(r"^\s*https?://\S+\s*$"),
}
# Líneas sospechosas que NO se borran, solo se avisa.
SUSPECT = re.compile(r"КонсультантПлюс|consultant\.ru|ГАРАНТ|garant\.ru", re.I)


def clean(path: Path) -> None:
    lines = path.read_text(encoding="utf-8").split("\n")
    kept, removed, samples = [], Counter(), {}
    for line in lines:
        for name, rx in PATTERNS.items():
            if rx.match(line):
                removed[name] += 1
                samples.setdefault(name, line.strip())
                break
        else:
            kept.append(line)

    bak = path.with_suffix(path.suffix + ".bak")
    if removed and not bak.exists():
        shutil.copy2(path, bak)
    if removed:
        path.write_text("\n".join(kept), encoding="utf-8")

    total = sum(removed.values())
    print(f"{path.name}: {total} líneas eliminadas")
    for name, n in removed.items():
        print(f"    {name}: {n}  (ej.: {samples[name]!r})")
    suspects = [l.strip() for l in kept if SUSPECT.search(l)]
    if suspects:
        print(f"    OJO, {len(suspects)} líneas sospechosas sin borrar, p. ej.: {suspects[0][:100]!r}")


def main() -> None:
    raw = Path(sys.argv[1] if len(sys.argv) > 1 else "data/raw")
    files = sorted(raw.glob("*.txt"))
    if not files:
        sys.exit(f"No hay .txt en {raw}")
    for f in files:
        clean(f)


if __name__ == "__main__":
    main()