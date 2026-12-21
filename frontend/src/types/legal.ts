export type Language = "es" | "ru" | "en";
export type SystemMode = "A" | "B" | "C" | "D" | "E";

/** Contrato frontend <-> backend. El backend FastAPI debe devolver exactamente esto. */
export interface LegalQueryRequest {
  question: string;
  language: Language;
  jurisdiction: "RU";
  systemMode: SystemMode;
  referenceDate: string; // YYYY-MM-DD: versión de la ley vigente en esa fecha
}

export interface LegalArticle {
  id: string;
  law: string; // "115-ФЗ"
  article: string; // "Ст. 20"
  title: string;
  excerpt: string;
  versionDate: string; // fecha de la redacción recuperada
  score: number; // relevancia 0..1
}

export interface LegalQueryResponse {
  answer: string; // puede contener marcadores [1], [2] que apuntan a articles[0], articles[1]
  citations: string[];
  articles: LegalArticle[];
  abstained: boolean;
  disclaimer: string;
  systemUsed: SystemMode;
  latencyMs?: number;
}
