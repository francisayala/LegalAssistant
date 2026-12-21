import type { LegalQueryRequest, LegalQueryResponse } from "./types/legal";

/** Modo demo (VITE_USE_MOCK=true): permite pulir la UI sin backend. Datos ficticios. */
export async function mockQuery(
  req: LegalQueryRequest,
): Promise<LegalQueryResponse> {
  await new Promise((r) => setTimeout(r, 900));

  if (/pizza|receta|futbol|fútbol/i.test(req.question)) {
    return {
      answer:
        "No encuentro base legal en 115-ФЗ, 109-ФЗ o 114-ФЗ para responder esta pregunta, así que prefiero no inventar una respuesta.",
      citations: [],
      articles: [],
      abstained: true,
      disclaimer:
        "Información orientativa. No sustituye el asesoramiento de un abogado.",
      systemUsed: req.systemMode,
    };
  }

  return {
    answer:
      "Respuesta de demostración. El plazo de registro migratorio depende de la nacionalidad y del tipo de estancia [1]. La obligación recae en la parte receptora, que notifica al organismo competente [2]. Esta respuesta es un texto de prueba: la real saldrá del modelo y del corpus legal.",
    citations: ["115-ФЗ ст. 20", "109-ФЗ ст. 7"],
    articles: [
      {
        id: "115-20",
        law: "115-ФЗ",
        article: "Ст. 20",
        title: "Obligaciones de registro del extranjero",
        excerpt:
          "[Texto de demostración. El texto oficial llegará con el corpus del RAG.]",
        versionDate: req.referenceDate,
        score: 0.91,
      },
      {
        id: "109-7",
        law: "109-ФЗ",
        article: "Ст. 7",
        title: "Notificación de la parte receptora",
        excerpt:
          "[Texto de demostración. El texto oficial llegará con el corpus del RAG.]",
        versionDate: req.referenceDate,
        score: 0.78,
      },
    ],
    abstained: false,
    disclaimer:
      "Información orientativa. No sustituye el asesoramiento de un abogado.",
    systemUsed: req.systemMode,
    latencyMs: 900,
  };
}
