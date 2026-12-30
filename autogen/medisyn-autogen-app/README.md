# MediSyn Research Workspace

Supports research teams drafting summaries and comparisons, with human approval before saving artifacts for later retrieval.

## Features and architecture

`app.py` provides the Streamlit interface. A Python state router in `src/graph.py` dispatches questions, summaries, and comparisons to the research agent. AutoGen AgentChat uses Gemini through an OpenAI-compatible client. `src/memory.py` manages SQLite-backed artifact storage and retrieval, and the application keeps recent turns as short-term context.

## Run locally

Set `GEMINI_API_KEY` or `GOOGLE_API_KEY` in your shell or project-local `.env`. The default memory path is `data/medisyn_memory.sqlite3`. Start a project in the interface, ask a research question, and review draft artifacts before approving them.

From this application directory, use Python 3.11, create and activate a virtual environment, then install and launch:

```sh
python -m pip install -r requirements.txt
streamlit run app.py
```

## Limitations

The memory database is created locally. The assistant can retrieve stored artifacts, but generated medical claims need verification against primary sources. The application is intended for research assistance.
