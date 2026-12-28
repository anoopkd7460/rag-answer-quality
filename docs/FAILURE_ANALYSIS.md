# Failure Analysis — RAG Answer Quality Lab

## 1. Introduction

This document analyzes the limitations and failures observed during the development and evaluation of the RAG Answer Quality Lab.

The objective is to identify what did not work as expected, understand the reasons behind those issues, evaluate their impact, and document possible improvements.

## 2. Evaluation Overview

The initial evaluation was performed using 10 manually curated benchmark questions with Top-K retrieval set to 5.

| Evaluation Metric | Recorded Result |
|---|---:|
| Hit Rate@5 | 100% |
| Precision@5 | 24% |
| Mean Reciprocal Rank (MRR) | 0.95 |
| Successful Answer Generation | 9/10 |
| Successfully Evaluated Answers | 8/10 |
| Average Faithfulness Score | 5/5 |
| Average Correctness Score | 5/5 |

The faithfulness and correctness scores were generated using an LLM-based evaluator. They are preliminary automated estimates and have not been independently validated by human evaluators.

## 3. Issues Identified

### 3.1 Gemini API Rate Limiting

**Observed issue:**

During the full evaluation, two Gemini API operations were affected by HTTP 429 (Resource Exhausted) errors.

- One answer-generation request failed.
- One answer-quality evaluation request failed.

**Root cause:**

The Gemini API free-tier request-per-minute quota was exceeded during evaluation.

**Impact:**

The system could not generate an answer for one benchmark question, while another generated answer could not be evaluated by the LLM judge.

**Proposed improvement:**

- Introduce configurable delays between API requests.
- Implement bounded retries with exponential backoff.
- Add evaluation checkpointing and resume support.
- Run evaluations in smaller batches or use an API quota appropriate for the workload.

### 3.2 Low Precision@5

**Observed issue:**

The retrieval evaluation achieved 100% Hit Rate@5 but only 24% Precision@5.

**Root cause:**

The retrieval system successfully returned at least one relevant source for every benchmark question. However, several other retrieved positions contained documents that were not labelled relevant in the benchmark.

**Impact:**

Although relevant information was consistently retrieved, the top-five results included additional sources that reduced retrieval precision.

**Proposed improvement:**

- Review incorrectly ranked and irrelevant retrieved documents.
- Improve document chunking and content organization where necessary.
- Experiment with hybrid retrieval combining semantic search and BM25.
- Introduce a reranking model.
- Compare different Top-K values.
- Review benchmark relevance labels for completeness.

### 3.3 Limited Benchmark Dataset

**Observed issue:**

The initial benchmark contains only 10 manually curated questions.

**Root cause:**

The benchmark was designed as an initial development and validation dataset rather than a comprehensive evaluation dataset.

**Impact:**

The results cannot establish system performance across all possible question types, paraphrases, ambiguous queries, or out-of-domain questions.

**Proposed improvement:**

- Increase the number of benchmark questions.
- Include different phrasings of the same questions.
- Add ambiguous and challenging queries.
- Include questions that cannot be answered from the knowledge base.
- Validate reference answers and relevant-source labels manually.

### 3.4 Limitations of Automated LLM Evaluation

**Observed issue:**

The project uses Gemini as an automated judge to evaluate faithfulness and answer correctness.

**Root cause:**

LLM-based evaluation can introduce evaluator bias and may sometimes assign overly optimistic scores.

**Impact:**

A high automated score does not necessarily establish that every answer is factually correct or fully supported.

**Proposed improvement:**

- Validate a sample of generated answers manually.
- Compare automated scores with human assessments.
- Use separate models for generation and evaluation where practical.
- Maintain transparent evaluation records.

## 4. Summary of Failures

| Issue | Cause | Impact |
|---|---|---|
| Gemini HTTP 429 | API request quota exceeded | Two incomplete evaluation operations |
| Low Precision@5 | Irrelevant or unlabelled sources among top-five results | Reduced retrieval precision |
| Small benchmark | Only 10 evaluation questions | Limited generalizability |
| LLM judge limitations | Automated evaluator bias | Scores require human validation |

## 5. Conclusion

The RAG Answer Quality Lab successfully demonstrates an end-to-end Retrieval-Augmented Generation pipeline integrating document ingestion, chunking, embedding generation, semantic retrieval, Gemini-based answer generation, automated evaluation, and an interactive Streamlit interface.

The initial benchmark demonstrates promising retrieval performance, with a 100% Hit Rate@5 and an MRR of 0.95. However, the evaluation also identified API rate-limit interruptions, lower retrieval precision, and limitations associated with the small benchmark dataset and automated evaluation.

These findings provide clear directions for future improvements, including more reliable API request handling, better retrieval ranking, expanded benchmark coverage, and human-validated answer evaluation.

The project therefore documents not only the implemented functionality but also the limitations and engineering improvements identified during development.
