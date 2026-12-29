# Evaluation summary

## Retrieval on the sample documents

Measured on 29 December 2026 with the seven fictional documents in `data/sample` and the 59 English and Russian questions in `eval/questions.jsonl`.

| Search | Split | Correct document first | Unrelated questions refused |
| --- | --- | --- | --- |
| Word hashing | tuning | 9 / 17 | 6 / 12 |
| `bge-m3`, threshold 0.50 | tuning | 13 / 17 | 12 / 12 |
| Word hashing | held-out | 8 / 18 | 6 / 12 |
| `bge-m3`, threshold 0.50 | held-out | 14 / 18 | 12 / 12 |

The threshold was chosen on the tuning questions only. The held-out questions were then run with `bge-m3`. A later router fix, found in review, left all four results unchanged.

To repeat the measurement after indexing the samples:

```powershell
docker compose exec api python scripts/measure_retrieval.py --split test --verbose
```

Limits: the set is small, and the same author wrote the documents and the questions. Unrelated questions that are close to the topic are harder: in a separate check with 12 of them, such as a lost phone or a Schengen visa, only 6 were refused. It measures which document is found and whether unrelated questions are refused, not the wording of answers.

## Historical results

The figures below are historical offline/demo evidence. They were not rerun for this public candidate.

### Intent and source router

- Training set: 154 examples across 12 labels.
- Three-fold cross-validation accuracy: 0.617 ± 0.064.
- Clean holdout: 36 questions, no exact normalized text overlap with training; learned-classifier and router accuracy: 1.000.
- Source-policy accuracy: 1.000 on 18 source-scored examples.

The sample is small and domain-specific. These router metrics do not measure generated-answer quality, source freshness, or production reliability.

### Local LLM integration

A historical single-query Ollama smoke check produced a grounded answer for one passport-service question. It was an integration example, not a quality benchmark, and was not rerun from a clean build of this candidate.
