# Marketing Content Agents

Helps marketing teams turn a topic, target audience, and brand guidelines into a draft with SEO suggestions and editorial checks.

## Features and architecture

The Streamlit interface in `app/streamlit_app.py` selects a CrewAI or LangGraph pipeline from `app/pipelines/`. Each pipeline coordinates research, writing, SEO, and review. The application can save content and an intermediate trace to `outputs/`. A Dockerfile and CLI are included.

## Run locally

Set `OPENAI_API_KEY` in your shell or project-local `.env` for model-backed generation. Submit a brief through Streamlit, or inspect CLI options with `python -m app.cli --help`.

From this application directory, create and activate a virtual environment, then install and launch:

```sh
python -m pip install -r requirements.txt
streamlit run app/streamlit_app.py
```

## Limitations

The LLM adapter has a deterministic stub, but the research workflow can still contact web search. Automated checks are limited to heuristics such as citation consistency, keyword coverage, and SEO fields. Verify claims and sources before publishing.
