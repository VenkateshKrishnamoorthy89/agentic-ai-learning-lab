# Legal Document Review

Helps contract reviewers locate clauses, ask document-specific questions, and produce first-pass summaries of text-based PDFs.

## Features and architecture

Streamlit handles upload, text preview, and queries in `app.py`. LangChain pipelines use Gemini for summaries and answers, with a FAISS index providing relevant PDF passages for retrieval-augmented question answering.

## Run locally

Set `GOOGLE_API_KEY` in your shell or enter it in the sidebar. Upload a text-based PDF you are authorized to process.

From this application directory, use Python 3.12, create and activate a virtual environment, then install and launch:

```sh
python -m pip install -r requirements.txt
streamlit run app.py
```

## Limitations

No PDFs are bundled. Scanned documents need text extraction first, and encrypted or unsupported PDFs may fail. Verify generated answers against the document before relying on them.
