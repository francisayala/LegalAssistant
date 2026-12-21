export type Language = 'es' | 'ru' | 'en';
export type SystemMode = 'A' | 'B' | 'C' | 'D' | 'E';

export interface RetrievedArticle {
  id: string;
  law: string;          // e.g., "115-ФЗ"
  article: string;      // e.g., "Статья 13.3"
  part?: string;        // e.g., "Часть 1"
  structuralPath: string;
  originalTextRu: string;
  validFrom: string;
  sourceUrl: string;
  score: number;
}

export interface LegalQueryRequest {
  question: string;
  language: Language;
  jurisdiction: 'RU';
  systemMode: SystemMode;
  referenceDate: string; // YYYY-MM-DD
}

export interface LegalQueryResponse {
  answer: string;
  citations: string[];
  abstained: boolean;
  systemUsed: SystemMode;
  articles: RetrievedArticle[];
  disclaimer: string;
}
