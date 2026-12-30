# Feedback Analysis and Ticketing

Helps product and support teams turn app reviews and support emails into categorized, prioritized tickets for human review.

## Features and architecture

`streamlit_app.py` provides the dashboard, manual override, and analytics views. `src/pipeline.py` orchestrates batch processing, `src/agents.py` contains the CrewAI and LangChain/OpenAI components and rule-based fallback, and `src/io_utils.py` handles CSV input and output. The dashboard supports confidence thresholds and category-based priorities.

## Run locally

From this application directory, create and activate a virtual environment. The existing generator creates synthetic inputs locally.

```sh
python -m pip install -r requirements.txt
python scripts/generate_mock_data.py --out_dir data
streamlit run streamlit_app.py
```

Set `OPENAI_API_KEY` in your shell or project-local `.env` for model-backed processing. The input directory defaults to `data/`, and the output directory defaults to `outputs/`.

## Limitations

No feedback datasets or generated tickets are bundled. The app writes CSV outputs for review, with classification quality dependent on input and model. Keep customer feedback in approved systems and review tickets before acting on them.

## Usage notice

For educational/demo use.
