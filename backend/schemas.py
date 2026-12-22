from typing import Literal, Optional
from pydantic import BaseModel, ConfigDict, Field
from pydantic.alias_generators import to_camel


class CamelModel(BaseModel):
    model_config = ConfigDict(alias_generator=to_camel, populate_by_name=True)


class QueryRequest(CamelModel):
    question: str = Field(min_length=3, max_length=1500)
    language: Literal["es", "ru", "en"] = "es"
    jurisdiction: Literal["RU"] = "RU"
    system_mode: Literal["A", "B", "C", "D", "E"] = "D"
    reference_date: str = Field(pattern=r"^\d{4}-\d{2}-\d{2}$")


class LegalArticle(CamelModel):
    id: str
    law: str
    article: str
    title: str
    excerpt: str
    version_date: str
    score: float


class QueryResponse(CamelModel):
    answer: str
    citations: list[str]
    articles: list[LegalArticle]
    abstained: bool
    disclaimer: str
    system_used: str
    latency_ms: Optional[int] = None
