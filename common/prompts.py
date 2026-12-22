"""Prompts compartidos por el dataset, el entrenamiento y el backend.
IMPORTANTE: si cambias algo aquí, hay que regenerar el dataset y reentrenar."""

ABSTAIN_MARKER = "[SIN_BASE_LEGAL]"
MAX_PASSAGE_CHARS = 1800
LANG_NAME = {"es": "Spanish", "ru": "Russian", "en": "English"}

ABSTAIN_TEXT = {
    "es": "No encuentro base legal suficiente en las normas disponibles para responder con seguridad.",
    "ru": "В доступных нормах я не нахожу достаточного правового основания для надёжного ответа.",
    "en": "I can't find a sufficient legal basis in the available provisions to answer reliably.",
}
DISCLAIMER = {
    "es": "Información orientativa. No sustituye el asesoramiento de un abogado.",
    "ru": "Информация носит справочный характер и не заменяет консультацию юриста.",
    "en": "For guidance only. It does not replace advice from a lawyer.",
}

_BASE = "You are a legal assistant specialised in Russian migration law (Federal Laws 115-FZ, 109-FZ and 114-FZ). "
SYSTEM_RAG = (
    _BASE
    + "Answer ONLY from the numbered provisions in the context. Cite every provision you rely on as [n]. "
    "If the context does not contain the legal basis for the question, or the question is outside Russian "
    f"migration law, reply with the exact marker {ABSTAIN_MARKER} followed by one short sentence. "
    "Never invent articles. Answer in {lang}."
)
SYSTEM_NOCTX = (
    _BASE
    + "Answer from your knowledge and cite the law and article as (115-ФЗ, ст. N). If you are not sure of the "
    "legal basis, or the question is outside Russian migration law, reply with the exact marker "
    f"{ABSTAIN_MARKER} followed by one short sentence. Never invent articles. Answer in {{lang}}."
)


def format_context(passages):
    blocks = []
    for i, p in enumerate(passages, 1):
        head = f"[{i}] {p['law']} {p['article']} ({p['version_date']}) {p['title']}".strip()
        blocks.append(f"{head}\n{p['text'][:MAX_PASSAGE_CHARS]}")
    return "\n\n".join(blocks)


def build_messages(question, language, passages=None):
    """passages=None -> prompt sin contexto (sistemas A y C); lista -> prompt RAG (B, D, E)."""
    if passages is None:
        system, user = SYSTEM_NOCTX.format(lang=LANG_NAME[language]), question
    else:
        system = SYSTEM_RAG.format(lang=LANG_NAME[language])
        ctx = format_context(passages) or "(no provisions found)"
        user = f"Context:\n{ctx}\n\nQuestion: {question}"
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


def build_translate_messages(question):
    return [
        {"role": "system", "content": "Translate the user's legal question into Russian. Output only the translation."},
        {"role": "user", "content": question},
    ]
