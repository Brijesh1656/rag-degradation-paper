# Retrieval Degradation in Multi-Turn Agentic RAG Systems

**Observations from a Production Deployment**

[![Paper](https://img.shields.io/badge/Paper-PDF-red)](./Retrieval_Degradation_in_Multi_Turn_Agentic_RAG_Systems.pdf)
[![LaTeX](https://img.shields.io/badge/Source-LaTeX-blue)](./Paper.tex)
[![Status](https://img.shields.io/badge/Status-Preprint%20(not%20peer%20reviewed)-orange)](#)
[![License](https://img.shields.io/badge/License-Research-green)](#)

> **Author:** Brijesh Singh — Independent Researcher, Hyderabad, India  
> **Contact:** singh.brijesh.ac@gmail.com · [GitHub](https://github.com/Brijesh1656) · [Portfolio](https://brijeshsingh-ai.netlify.app)

---

## Abstract

Retrieval-Augmented Generation (RAG) performs well on single-turn QA benchmarks, but production **agentic RAG systems** decompose a problem into sub-queries and retrieve once per reasoning turn, and existing evaluations do not examine how retrieval behaves across these turns. This paper studies **multi-turn retrieval degradation**, defined as a decline in retrieval similarity across the sequential reasoning turns of a session.

Using instrumented logs of **150 sessions (550 turns)** from [Math Professor AI](https://math-professor-agent-k6h4.vercel.app), a publicly deployed mathematics tutoring system with a TF-IDF retriever, the paper reports:

- A **modest decline** in mean top-chunk similarity of **−0.0075 per turn** (*p* = 0.004, session-clustered). Between turn 1 and turn 4 the decline is 6.6% (unpaired *p* = 0.046); the paired within-session change is not significant (*p* = 0.17).
- A **moderate correlation** between similarity and accumulated reasoning length (Pearson *r* = −0.283, *p* < 0.0001).
- **No causal claim.** In this system the retrieval query contains only the original question and the current sub-query, so the decline cannot come from context affecting the retriever. With session fixed effects, context length and turn number cannot be separated.
- **No reliable evidence of keyword drift** between consecutive sub-queries (slope −0.006 per transition, *p* = 0.56).
- An **exploratory** turn-aware estimator (AUROC = 0.634) and a context-length baseline (AUROC = 0.695) for predicting final-answer feedback on 102 labeled sessions. With only 8 negative labels, all confidence intervals include chance.

The paper lists candidate explanations and the controlled experiments needed to separate them, and argues for per-step retrieval evaluation and logging of the exact retriever input.

## Key Findings

| Finding | Detail |
|---|---|
| Per-turn decline | Slope of **−0.0075** similarity per turn (95% CI [−0.0126, −0.0024], *p* = 0.004, session-clustered) |
| Turn 1 → turn 4 | Mean similarity **0.323 → 0.301** (6.6%), unpaired *p* = 0.046; paired within sessions *p* = 0.17 |
| Selection effect | Sessions that reach turn 4 had lower turn-1 similarity than those that stop earlier (0.311 vs 0.353, Welch *p* = 0.033) |
| Context growth | 4.3× increase in accumulated reasoning tokens, from 482 (turn 1) to 2,095 (turn 4) |
| Context vs similarity | Pearson *r* = −0.283 (bootstrap 95% CI [−0.36, −0.20]); not separable from turn number within sessions |
| Keyword drift | No reliable evidence (consecutive sub-query similarity 0.257 → 0.247 → 0.243, slope *p* = 0.56) |
| Estimator | Exploratory only; all confidence intervals include chance (8 negative labels) |
| Query anchoring | **Untested**: it was enabled in every logged turn |

---

## Empirical Results

### Figure 1: Context Length Growth Across Turns

Accumulated reasoning grows roughly linearly, from **482 tokens** at turn 1 to **2,095 tokens** at turn 4 (4.3×). Variance also increases at higher turns.

<p align="center">
  <img src="fig/figure1_context_growth.png" alt="Context length growth across reasoning turns" width="700"/>
</p>

---

### Figure 2: Retrieval Similarity Across Turns

Mean TF-IDF cosine similarity of the top chunk falls from **0.323** (turn 1) to **0.301** (turn 4); turn 5 has only 3 sessions. The decline is gradual and not significant at every transition (turn 1 → 2: *p* = 0.48).

<p align="center">
  <img src="fig/figure2_retrieval_quality.png" alt="Retrieval similarity across turns" width="700"/>
</p>

| Turn | Sessions | Mean Similarity | Mean Tokens |
|:---:|:---:|:---:|:---:|
| 1 | 150 | 0.323 | 482 |
| 2 | 147 | 0.316 | 972 |
| 3 | 142 | 0.307 | 1,464 |
| 4 | 108 | 0.301 | 2,095 |
| 5 | 3 | 0.278 | 3,611 |

Means are over all 550 turns, including three Tier 2 turns whose similarity is recorded as 0.

---

### Figure 3: Similarity Between Consecutive Sub-queries

Mean TF-IDF similarity between consecutive sub-queries is 0.257 (turns 1–2), 0.247 (turns 2–3) and 0.243 (turns 3–4). The decrease is not statistically reliable (*p* = 0.56).

<p align="center">
  <img src="fig/figure3_keyword_drift.png" alt="Similarity between consecutive sub-queries" width="700"/>
</p>

---

### Figure 4: Context Length vs Retrieval Similarity

Moderate negative correlation between accumulated reasoning length and top-chunk similarity (Pearson *r* = −0.283, *p* < 0.0001, *n* = 547 Tier 1 turns; Spearman ρ = −0.295). Because accumulated context never enters the retrieval query here, context length is best read as a proxy for position in the plan and problem complexity, not as a cause.

<p align="center">
  <img src="fig/figure4_scatter.png" alt="Scatter plot of context length vs retrieval similarity" width="700"/>
</p>

---

### Figure 5: Estimator ROC Curve (exploratory)

The turn-aware estimator reaches AUROC = **0.634** on **102 labeled sessions** (94 correct, 8 incorrect). With only 8 negative labels, all intervals include 0.5, so this result is exploratory.

<p align="center">
  <img src="fig/figure5_roc_curve.png" alt="ROC curve for the turn-aware estimator" width="700"/>
</p>

---

## System Under Study: Math Professor AI

The paper studies [Math Professor AI](https://math-professor-agent-k6h4.vercel.app), a publicly deployed agentic RAG system for step-by-step mathematics tutoring ([source code](https://github.com/Brijesh1656/Math-Professor-Ai)):

| Component | Technology | Function |
|---|---|---|
| Input Guardrail | Gemini 2.5 Flash | Binary math-relevance validation |
| Question Extraction | Gemini 2.5 Flash | Extract questions from documents |
| Semantic Retrieval | TF-IDF + Cosine Similarity | Document chunk retrieval (top-3) |
| KB Fallback | Keyword Matching | Pre-stored answer lookup |
| Web Grounding | Google Search API | Real-time web retrieval |
| Solution Engine | Gemini 2.5 Pro | Step-by-step answer generation |
| Answer Refinement | Gemini 2.5 Pro | Refine answers from human feedback |
| Feedback Loop | React / TypeScript | Human correction collection |

The retrieval query for turn *i* is the original question followed by sub-query *q*<sub>i</sub> (query anchoring). Accumulated reasoning is used only for generation, never for retrieval.

## Candidate Explanations (untested)

The logs cannot distinguish between these. The paper lists them with the controlled experiments that would separate them:

1. **Sub-query specificity and plan structure** — Later sub-queries tend to be more specific or computational and share fewer terms with the indexed chunks.
2. **Problem difficulty** — Harder problems produce longer reasoning and may also match the index less well.
3. **Query composition and index coverage** — Similarity depends on how much each sub-query adds to or dilutes the anchored original question, and on a small index whose IDF is recomputed from its own chunks.
4. **Context effects in other designs** — In systems whose retrieval queries are conditioned on accumulated context, interference could arise (e.g. Liu et al., 2024; Ma & Okazaki, 2026). This system does not work that way, so the data do not test these mechanisms.

## Turn-Aware Confidence Estimator (exploratory)

```
conf(t, |C|, g) = g × exp(−α × t) × (1 − β × log(|C| / C_base))
```

Where:
- `t` = current reasoning turn number
- `|C|` = current context token count
- `g` = raw TF-IDF cosine similarity of the top chunk
- `C_base` = 482 tokens (mean turn-1 context length)
- `α = 0.18` (turn-number decay)
- `β = 0.09` (context length penalty)

The parameters were not cross-validated, and `C_base` was computed on the same data used for evaluation.

### Performance (102 labeled sessions, 8 incorrect)

| Method | AUROC | 95% CI |
|---|---|---|
| Random baseline | 0.500 | — |
| Turn number only | 0.563 | [0.30, 0.80] |
| Grounding similarity only | 0.553 | [0.37, 0.74] |
| Turn-aware estimator | 0.634 | [0.43, 0.84] |
| Context length only | 0.695 | [0.42, 0.92] |

All intervals include chance (0.5), and the 95% CI for the difference between context length and turn number is [−0.04, +0.28]. Labels sit on the last turn of each session, so these features describe session length and final context size, not the quality of any single retrieval.

## Limitations

- Single system, single domain (mathematics), one deployment over three days (150 sessions, 145 distinct questions).
- TF-IDF similarity is not a relevance judgment, and there are no relevance labels.
- Small researcher-prepared index; scores are not comparable across indices.
- Correctness labels are users' own feedback, available for 68% of sessions, with only 8 errors.
- The results are associations, not causal effects. Query anchoring was enabled in every logged turn, so its effect is untested.

## Repository Structure

```
rag-degradation-paper/
├── Paper.tex                                                    # LaTeX source
├── Retrieval_Degradation_in_Multi_Turn_Agentic_RAG_Systems.pdf  # Compiled paper
├── references.bbl                                               # Bibliography entries
├── code/                                                        # Analysis code
│   └── analysis.py                                              # Statistical analysis and figure generation
├── fig/                                                         # Figures
│   ├── figure1_context_growth.png                               # Context length growth across turns
│   ├── figure2_retrieval_quality.png                            # Retrieval similarity across turns
│   ├── figure3_keyword_drift.png                                # Consecutive sub-query similarity
│   ├── figure4_scatter.png                                      # Context length vs retrieval similarity
│   └── figure5_roc_curve.png                                    # Estimator ROC curve
└── README.md                                                    # This file
```

## Building the Paper

Compile with a standard LaTeX distribution:

```bash
pdflatex Paper.tex
pdflatex Paper.tex   # Run twice for references and cross-links
```

**Required packages:** `amsmath`, `booktabs`, `pgfplots`, `tikz`, `hyperref`, `fancyhdr`, `xcolor`, `microtype`, `caption`, `float`, `titlesec`, `hanging`, and others (all standard in TeX Live / MiKTeX).

## Citation

If you find this work useful, please cite:

```bibtex
@misc{singh2026retrieval,
  author = {Singh, Brijesh},
  title  = {Retrieval Degradation in Multi-Turn Agentic RAG Systems: Observations from a Production Deployment},
  year   = {2026},
  note   = {Preprint, not peer reviewed}
}
```

## License

This work is shared for research and educational purposes. Please contact the author for any reuse inquiries.
