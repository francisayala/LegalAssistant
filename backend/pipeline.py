"""Sistemas: A base | B base+RAG | C QLoRA | D QLoRA+RAG | E = D con la pregunta traducida al ruso para recuperar."""
import re, sys, time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.prompts import ABSTAIN_MARKER, ABSTAIN_TEXT, DISCLAIMER, build_messages, build_translate_messages

from . import llm
from .rag import Retriever
from .schemas import LegalArticle, QueryRequest, QueryResponse

ADAPTER = {"A": "base", "B": "base", "C": "C", "D": "D", "E": "D"}
USES_RAG = {"B", "D", "E"}
TOP_K = 4
_MARK = re.compile(r"\s?\[(\d+)\]")
_LAW_REF = re.compile(r"(\d{2,3}-ФЗ)[^\d\n]{0,14}?ст\w*\.?\s*(\d+(?:\.\d+)?)")


async def run_query(req: QueryRequest, retriever: Retriever, exclude=frozenset()) -> QueryResponse:
    t0 = time.perf_counter()
    mode, lang = req.system_mode, req.language

    passages = None
    if mode in USES_RAG:
        q = req.question
        if mode == "E":
            q = (await llm.generate("base", build_translate_messages(req.question), 120)).strip() or q
        passages = retriever.search(q, req.reference_date, TOP_K, exclude)

    raw = (await llm.generate(ADAPTER[mode], build_messages(req.question, lang, passages))).strip()

    def done(answer, citations, articles, abstained):
        return QueryResponse(
            answer=answer, citations=citations, articles=articles, abstained=abstained,
            disclaimer=DISCLAIMER[lang], system_used=mode, latency_ms=int((time.perf_counter() - t0) * 1000),
        )

    if raw.startswith(ABSTAIN_MARKER):
        return done(raw[len(ABSTAIN_MARKER):].strip() or ABSTAIN_TEXT[lang], [], [], True)

    used: list[int] = []

    def keep_valid(m):  # elimina marcadores [n] inventados (fuera del contexto)
        n = int(m.group(1))
        if passages and 1 <= n <= len(passages):
            if n not in used:
                used.append(n)
            return m.group(0)
        return ""

    answer = _MARK.sub(keep_valid, raw).replace(ABSTAIN_MARKER, "").strip()

    if passages is not None:
        citations = [f"{passages[n-1]['law']} {passages[n-1]['article']}" for n in used]
        articles = [
            LegalArticle(
                id=p["id"], law=p["law"], article=p["article"], title=p["title"],
                excerpt=p["text"][:320] + ("…" if len(p["text"]) > 320 else ""),
                version_date=p["version_date"], score=p["score"],
            )
            for p in passages
        ]
    else:
        citations = list(dict.fromkeys(f"{l} ст. {n}" for l, n in _LAW_REF.findall(answer)))
        articles = []
    return done(answer, citations, articles, False)
