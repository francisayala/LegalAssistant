"""PDF de una ley -> data/raw/<ley>__<fecha>.txt (texto limpio, listo para build_corpus.py)
Uso:  python data/scripts/pdf_to_txt.py ruta/115-FZ.pdf --law 115-FZ [--date 2025-01-01]
Si no das --date intenta leer 'Редакция от DD.MM.YYYY' de las primeras páginas (compruébalo)."""
import argparse, re, sys
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
NOISE = re.compile(r"КонсультантПлюс|consultant\.ru|garant\.ru|Документ предоставлен|Дата сохранения|^\s*Страница \d+ из \d+\s*$|^\s*\d{1,3}\s*$", re.I)
AMEND_START = re.compile(r"^\((?:в ред\.|п\.|пп\.|абз\.|абзац|ч\.|часть|статья|введен|введена|введены|утратил|утрата|наименование|название|дополнен|измен|см\.)", re.I)


def read_pages(path):
    """PyMuPDF si está instalado; si no, pypdf (puro Python, funciona en cualquier versión de Python)."""
    for name in ("pymupdf", "fitz"):
        try:
            mod = __import__(name)
            return [pg.get_text("text") for pg in mod.open(path)]
        except ImportError:
            continue
    try:
        from pypdf import PdfReader
    except ImportError:
        sys.exit("Falta un lector de PDF. Instala uno:  pip install pymupdf   (o, si falla:  pip install pypdf)")
    return [(pg.extract_text() or "") for pg in PdfReader(path).pages]


NOTE = re.compile(r"\([^()]*?(?:в ред\.|введен\w*|утратил\w*)[^()]*\)", re.S | re.I)
DMY = re.compile(r"от (\d{2})\.(\d{2})\.(\d{4})")


def amendments(raw: str):
    """(nº de notas de enmienda, fecha más reciente que citan) -> indica si el PDF está consolidado."""
    dates = []
    for note in NOTE.findall(raw):
        dates += [f"{y}-{m}-{d}" for d, m, y in DMY.findall(note)]
    dates = [d for d in dates if d <= date.today().isoformat()]
    return len(NOTE.findall(raw)), (max(dates) if dates else None)


def clean(raw: str) -> str:
    out, in_note = [], False
    for line in raw.splitlines():
        s = line.strip()
        if not s or NOISE.search(s):
            continue
        if in_note:                       # nota de enmienda de varias líneas "(в ред. ... )"
            in_note = not s.endswith(")")
            continue
        if AMEND_START.match(s):
            in_note = not s.endswith(")")
            continue
        out.append(s)
    text = "\n".join(out)
    return re.sub(r"(\w)-\n(\w)", r"\1\2", text)   # une palabras partidas por guion de fin de línea


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("pdf"); ap.add_argument("--law", required=True); ap.add_argument("--date")
    a = ap.parse_args()
    pages = read_pages(a.pdf)
    raw = "\n".join(pages)
    if len(raw.strip()) < 500:
        sys.exit("Este PDF casi no tiene texto: parece un escaneo. Hace falta OCR o descargar otra versión (Consultant/Garant en PDF con texto).")
    n_notes, last_amend = amendments(raw)
    print(f"Notas de enmienda encontradas: {n_notes}; la más reciente cita: {last_amend or 'ninguna'}")
    ver = a.date
    if not ver:
        m = re.search(r"[Рр]едакци[яи] от (\d{2})\.(\d{2})\.(\d{4})", "\n".join(pages[:3]))
        if m:
            ver = f"{m.group(3)}-{m.group(2)}-{m.group(1)}"
            print(f"Fecha detectada ('Редакция от'): {ver}")
        elif last_amend:
            ver = last_amend
            print(f"Sin 'Редакция от'. Uso la última enmienda citada como fecha de la redacción: {ver} (aproximada)")
        else:
            sys.exit("Sin notas de enmienda ni fecha: probablemente es el texto ORIGINAL. Pásala con --date AAAA-MM-DD (fecha de firma).")
    if last_amend and last_amend > ver:
        print(f"AVISO: el texto cita enmiendas de {last_amend}, posteriores a {ver}. Probablemente la redacción es de {last_amend}; repite con --date {last_amend}.")
    if n_notes == 0:
        print("AVISO: no hay notas de enmienda. Si el PDF es de una ley que ha cambiado, es el texto original (desactualizado).")
    date_str = ver
    text = clean(raw)
    n = len(re.findall(r"^Статья\s+\d", text, re.M))
    out = ROOT / "data/raw" / f"{a.law.upper()}__{date_str}.txt"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text, encoding="utf-8")
    print(f"{len(pages)} páginas -> {out.name}: {len(text):,} caracteres, {n} encabezados 'Статья'")


if __name__ == "__main__":
    main()