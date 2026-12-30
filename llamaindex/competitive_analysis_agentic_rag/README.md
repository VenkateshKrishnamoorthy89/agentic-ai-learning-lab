# Competitive Analysis Agent

Helps strategy teams explore a structured competitor dataset and see the retrieved records behind an answer.

## Features and architecture

`src/preprocess.py` validates and cleans CSV records. `src/indexing.py` builds a LlamaIndex vector index with Cohere embeddings, and `src/agent.py` queries it using an agentic RAG workflow. The Streamlit interface displays answers, retrieved sources, and query history. A CLI is available through `python cli.py`.

## Run locally

Set `COHERE_API_KEY` in your shell or project-local `.env`. Create `data/competitors.csv` with these headers:

```csv
competitor_name,product_description,marketing_strategy,financial_summary,last_updated
```

From this application directory, create and activate a virtual environment, then install and launch:

```sh
python -m pip install -r requirements.txt
streamlit run app.py
```

## Limitations

The dataset and vector index are generated or supplied locally. On first use, indexing calls Cohere and writes to `storage/`. Answers reflect the supplied records, and a previously persisted index may need rebuilding after a dataset change.
