# TechTrend Support Agent

Helps support teams route customer requests and keep conversation context between turns.

## Features and architecture

`graph.py` defines the LangGraph support workflow. `tools.py` holds the workflow tools, `llm.py` selects the mock or OpenAI-backed mode, and `memory_store.py` stores conversation data in SQLite. The Streamlit interface exposes the conversation workflow.

## Run locally

Use the default mock mode for demonstration. To enable OpenAI, set `USE_REAL_LLM=true` and `OPENAI_API_KEY` in your shell or project-local `.env`. Omit `DB_PATH` to use the default local SQLite path.

From this application directory, use Python 3.12, create and activate a virtual environment, then install and launch:

```sh
python -m pip install -r requirements.txt
streamlit run app.py
```

## Limitations

Mock responses are illustrative. SQLite state is local, and no database is bundled. OpenAI mode depends on provider access.
