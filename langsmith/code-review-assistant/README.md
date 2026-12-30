# TechBit Code Review Assistant

Helps engineering teams triage issues in Python snippets and collect structured review feedback with optional traceability.

## Features and architecture

`app/streamlit_app.py` accepts code and optional review context. `src/reviewer.py` builds a LangChain pipeline backed by Gemini, with structured models and validators in `src/`. LangSmith tracing can capture run metadata and tags. An existing review scenario runner is included under `scripts/`.

## Run locally

Set `GOOGLE_API_KEY` in your shell or project-local `.env`. To enable LangSmith tracing, set `LANGCHAIN_TRACING_V2=true`, `LANGCHAIN_API_KEY`, and optionally `LANGCHAIN_PROJECT`.

From this application directory, create and activate a virtual environment, then install and launch:

```sh
python -m pip install -r requirements.txt
streamlit run app/streamlit_app.py
```

## Limitations

Reviews are advisory and operate on the submitted snippet and context. Gemini receives submitted content, and enabled tracing may capture review inputs and outputs. Use code you are authorized to send to these services.
