# Benchmark RAG Industriel OHADA — Évaluation Comparative

- **Date d'exécution :** 2026-12-18 11:14 UTC
- **Dataset :** v1.0.0 (Corpus juridique et comptable OHADA (AUDCIF 2017, AUSCGIE 2014, AUPSRVE 2023, SYCEBNL 2022) - 817 pages)
- **Questions évaluées par mode :** 24

## Tableau Comparatif des Architectures

| Architecture | Hit Rate@5 | Recall@5 | Multi-Hop Recall@5 | Refus Hors Corpus | Citations Certifiées | Faithfulness | Latence P50 | Latence P95 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `dense` | 100.0% | 100.0% | 100.0% | 0.0% | 0.0% | N/A | 679 ms | 878 ms |
| `hybrid` | 100.0% | 100.0% | 100.0% | 0.0% | 0.0% | N/A | 641 ms | 802 ms |
| `hybrid_rerank` | 100.0% | 100.0% | 100.0% | 100.0% | 0.0% | N/A | 1268 ms | 1557 ms |

## Légende des Métriques
- **Hit Rate@5 :** Proportion de questions répondables où au moins 1 page source attendue apparaît dans le Top 5.
- **Recall@5 :** Proportion moyenne des pages sources attendues retrouvées dans le Top 5 (strict sur les questions multi-sauts).
- **Refus Hors Corpus :** Taux de blocage propre (`insufficient_context`) sur les questions pièges hors domaine.
- **Citations Certifiées :** Réponses validées à 100 % par le pare-feu déterministe (zéro citation inventée).
- **Faithfulness :** Score d'audit LLM-as-a-Judge vérifiant l'absence d'extrapolation hors contexte.
