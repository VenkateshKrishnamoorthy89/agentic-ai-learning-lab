# Support Triage Assistant

Helps support teams prioritize incoming cases and draft replies using their own support records and policy documents.

## Features and architecture

`app.py` handles document upload, index construction, and triage in Streamlit. The `support_agent/` package ingests files, retrieves relevant context through a hybrid index, and uses an Agno agent with OpenAI for triage and reply drafting. The interface can save local session state.

## Run locally

Set `OPENAI_API_KEY` in your shell or project-local `.env`. After launch, upload support records in CSV or TXT and text-based policy PDFs, then select **Ingest & Build Index**.

From this application directory, create and activate a virtual environment, then install and launch:

```sh
python -m pip install -r requirements.txt
streamlit run app.py
```

## Limitations

No support records, policies, or indexes are bundled. The configured embedding model may require a download. Treat priorities and replies as drafts for human review.
