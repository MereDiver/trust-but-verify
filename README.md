# Probabilistic Disinformation Detection - Local Research Prototype

This is a local research prototype designed for reproducible experiments and discussion, not a production-ready fact-checking system.

Thesis title: **Trust, but Verify: A Probabilistic and Explainable Approach to Disinformation Detection with OSINT and Language Models**.

The prototype estimates reliability from interpretable components: linguistic and metadata signals, evidence retrieval relevance, optional supervised text classification, and optional local LLM-as-judge over retrieved evidence.

## Core Workflow

The Streamlit app is a demo and inspection layer. The core analysis is available independently through:

- `src/pipeline.py`
- `run_experiment.py`

For each input text, the pipeline:

1. cleans and normalizes text,
2. detects language,
3. optionally translates to an English pivot,
4. extracts approximate claims,
5. retrieves local and optionally external evidence,
6. reranks evidence with sentence-transformer similarity,
7. computes a baseline reliability score,
8. computes an evidence relevance/context score,
9. optionally computes a supervised TF-IDF + Logistic Regression score,
10. optionally runs Ollama as an evidence-constrained LLM judge,
11. generates rationale, limitations, claim-evidence alignments, snippets, and exportable results.

## Module Map

- `app.py`: Streamlit interface. It collects inputs, calls `run_pipeline()`, and displays/export results.
- `run_experiment.py`: reproducible local experiment runner.
- `src/pipeline.py`: central non-Streamlit orchestration.
- `src/preprocess.py`: cleaning, language detection, URL/hashtag/mention/emoji metadata, optional translation.
- `src/claim_extraction.py`: simple heuristic claim approximation.
- `src/evidence_store.py`: local evidence document/index persistence.
- `src/evidence_index.py`: builds local sentence-transformer evidence index.
- `src/retrieval.py`: local evidence retrieval with sentence-transformers and NumPy cosine similarity. No FAISS.
- `src/external_sources.py`: optional Wikipedia, Wikidata, NewsAPI, and FactCheck Tools retrieval.
- `src/context_scoring.py`: evidence relevance score based on retrieval similarity.
- `src/scoring.py`: explainable heuristic baseline reliability score.
- `src/supervised_verifier.py`: optional TF-IDF + Logistic Regression textual baseline.
- `src/llm_verifier.py`: optional Ollama verifier / LLM-as-judge.
- `src/linguistic.py`: sentiment, emotion lexicon, NER, and topic modeling for descriptive analysis.
- `src/grounded_response.py`: readable summary grounded in retrieved evidence snippets.

## Repository Structure

```text
disinfo/
├── app.py
├── run_experiment.py
├── README.md
├── requirements.txt
├── .env.example
├── data/
│   ├── datasets/
│   ├── evidence/
│   └── models/
├── outputs/
└── src/
    ├── pipeline.py
    ├── scoring.py
    ├── retrieval.py
    ├── llm_verifier.py
    └── ingest/
```

## Required vs Optional

Required for the local reproducible path:

- Python dependencies in `requirements.txt`
- local dataset or curated input file
- local evidence files/index if evidence retrieval is enabled

Optional:

- X API bearer token: demo-only single tweet or recent search.
- NewsAPI key: optional external OSINT.
- FactCheck API key: optional external OSINT.
- Ollama: optional local LLM-as-judge.
- spaCy model: optional NER.
- supervised model: optional TF-IDF + Logistic Regression baseline.

External APIs are disabled by default in the app and experiment runner. The main reproducible experiment should use local datasets or curated local examples.

## Installation

```bash
pip install -r requirements.txt
```

Create a local environment file from the example:

```bash
cp .env.example .env
```

Edit `.env` only on your local machine. Real API keys are not included in the repository.

Optional spaCy model:

```bash
python -m spacy download en_core_web_sm
```

Build or rebuild the local evidence index:

```bash
python -m src.evidence_index
```

Optional supervised baseline training:

```bash
python -m src.supervised_verifier --dataset liar --split train --model-path data/models/verifier.joblib --max-items 2000
```

Optional Ollama:

Ollama is the recommended no-cost LLM option for this prototype. It runs the model locally instead of using a paid LLM API. If Ollama is not installed or not running, the app and experiment script still work; the LLM-as-judge component simply returns no LLM score and records the limitation.

Install Ollama from <https://ollama.com>, then pull the local model:

```bash
ollama pull llama3.1:8b
```

Verify that the model runs:

```bash
ollama run llama3.1:8b
```

Keep Ollama active while using the app or experiment script with LLM judging enabled:

```bash
ollama serve
```

The default local endpoint is configured through `.env` / `.env.example`:

```bash
OLLAMA_MODEL="llama3.1:8b"
OLLAMA_URL="http://localhost:11434/api/generate"
```

## Run Streamlit

```bash
streamlit run app.py
```

Recommended thesis/demo modes:

- Manual text
- X single tweet
- Dataset/sample
- Local file

Single tweet mode is preferred for X examples because it is cheaper, easier to cache, and easier to document than broad live search.

For X API demonstrations, cache should remain enabled to avoid repeated paid calls for the same tweet. The thesis experiments should not depend on X API access; use local datasets or curated local examples for reproducible runs.

## Run Reproducible Experiments

Default LIAR validation experiment:

```bash
python run_experiment.py
```

Small run:

```bash
python run_experiment.py --max-items 5
```

Curated local file:

```bash
python run_experiment.py --input-file data/mock_tweets.jsonl --max-items 3
```

Manual text:

```bash
python run_experiment.py --text "Public health update: official report released today." --id manual-demo
```

Disable evidence:

```bash
python run_experiment.py --no-evidence
```

Enable optional external OSINT/search:

```bash
python run_experiment.py --use-external-osint
```

Enable optional LLM judge:

```bash
python run_experiment.py --use-llm --ollama-model llama3.1:8b
```

Outputs:

- `outputs/results.csv`
- `outputs/case_log.json`

The CSV includes identifiers, text, labels when available, scores, prediction, evidence counts, top evidence source, rationale, and limitations.

## API Keys and Reproducibility

The prototype can use optional external services through environment variables configured locally in `.env`. Start from `.env.example` and replace placeholders only on the machine where the project is executed.

- `X_BEARER_TOKEN` for X/Twitter single-tweet demo ingestion.
- `NEWS_API_KEY` for optional NewsAPI evidence retrieval.
- `FACTCHECK_API_KEY` for optional Google Fact Check Tools retrieval.
- `OLLAMA_URL` and `OLLAMA_MODEL` for the local Ollama LLM judge.

Real API keys, bearer tokens, and credentials should not be committed. The repository includes `.env.example` with placeholders only. The local `.env` file is ignored by Git.

The X API may require paid usage depending on the account and current API plan. A small pay-as-you-go credit was used for limited single-tweet demonstrations, but this is not required for the main reproducible experiment. The local experiment path should remain independent of X, NewsAPI, FactCheck Tools, and any paid LLM API.

External OSINT/search is useful for exploratory comparisons, but it depends on APIs, network availability, quotas, credentials, and time-varying results. The local-only configuration remains the most reproducible mode.

## Score Interpretation

`baseline_score`
: A heuristic linguistic and metadata reliability prior. It uses signals such as emotional wording, absolute claims, all caps, exclamation marks, URL presence, URL category, engagement, and evidence similarity.

`context_score`
: Evidence relevance signal from retrieved evidence similarity. It does not prove factual support by itself.

`supervised_score`
: Optional TF-IDF + Logistic Regression textual baseline. It is useful for comparison, but it does not check evidence.

`llm_judge_score`
: Optional Ollama evidence-constrained support score from 0 to 100. The judge is instructed to use only retrieved evidence.

`final_score`
: Configurable combination of available components. Missing or disabled components are ignored.

The app uses a weighted combination of available components. For the thesis, report which weights and thresholds were used.

## Methodological Limits

- Claim extraction is approximate and heuristic.
- Retrieval similarity measures relevance, not factual entailment.
- External APIs can change over time and should not be required for reproducibility.
- X API access is optional and may fail due to quota, billing, or authorization.
- The supervised model may learn dataset artifacts and should be treated as a baseline.
- Ollama output depends on the local model, prompt, and retrieved evidence quality.

The system should be described as a decision-support and research analysis prototype, not as an automated truth oracle.

## AI-Assisted Development Disclosure

Some implementation sections were refined with assistance from large language models used as coding assistants, including GPT-5.4, GPT-5.5, Claude Opus 4.6, and Claude Opus 4.7.

LLM assistance was used mainly to polish and clarify complex implementation logic in:

- `src/pipeline.py`: pipeline orchestration, failure-tolerant result schema, score combination, verdict labels, rationale generation, and claim-evidence alignment.
- `src/llm_verifier.py`: evidence-constrained LLM-as-judge prompt design, JSON response validation, and graceful fallback behavior.
- `src/scoring.py` and `src/context_scoring.py`: explainable heuristic scoring, context relevance interpretation, and rationale wording.
- `src/retrieval.py` and `src/external_sources.py`: local-first retrieval structure, reranking/deduplication logic, and optional OSINT adapter organization.
- `run_experiment.py`: reproducible experiment execution, export schema, and metrics reporting.
- `app.py`: Streamlit result inspection, export controls, and qualitative case logging.

The code documentation layer, including comments and docstrings, was also mainly written and polished with support from the same LLM assistants to improve readability and maintainability.

The methodological choices, final code integration, configuration, tests, and interpretation of results were reviewed manually. LLM assistance was used for implementation support and code/documentation refinement, not as an external source of factual evidence for the experiment. Runtime LLM use is limited to the optional local Ollama evidence judge, which is explicitly constrained to retrieved evidence.

## License / Academic Use

This repository is prepared as academic material for a Master's Thesis prototype. It is intended for local reproduction, methodological inspection, and discussion. It should not be deployed or presented as a production-ready fact-checking service.

The source code is released under the MIT License. The thesis document is distributed under the GNU Free Documentation License, as indicated in the submitted report.
