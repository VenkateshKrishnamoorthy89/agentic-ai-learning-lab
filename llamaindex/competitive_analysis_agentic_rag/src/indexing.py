import os
from llama_index.core import VectorStoreIndex, Document, StorageContext
from llama_index.core import load_index_from_storage
from llama_index.embeddings.cohere import CohereEmbedding
from llama_index.llms.cohere import Cohere
from dotenv import load_dotenv

from src.preprocess import load_and_clean_csv

load_dotenv()

COHERE_API_KEY = os.getenv("COHERE_API_KEY")
if not COHERE_API_KEY:
    raise ValueError(
        "COHERE_API_KEY is not set. Create a .env file in the project root with:\n"
        "COHERE_API_KEY=your_key_here\n"
        "Or set it as an environment variable."
    )

PERSIST_DIR = "storage"


def build_index():
    df = load_and_clean_csv("data/competitors.csv")

    docs = []
    for _, row in df.iterrows():
        text = f"""
Competitor Name: {row.get("competitor_name", "")}
Product Description: {row.get("product_description", "")}
Marketing Strategy: {row.get("marketing_strategy", "")}
Financial Summary: {row.get("financial_summary", "")}
Last Updated: {row.get("last_updated", "")}
""".strip()

        docs.append(
            Document(
                text=text,
                metadata={
                    "competitor_name": row.get("competitor_name", ""),
                    "last_updated": row.get("last_updated", ""),
                },
            )
        )

    embed_model = CohereEmbedding(
        model="embed-english-v3.0",
        input_type="search_document",
        api_key=COHERE_API_KEY,
    )

    # LLM is used by agent; index needs embeddings
    _llm = Cohere(model="command-a-03-2025", api_key=COHERE_API_KEY)

    index = VectorStoreIndex.from_documents(
        docs,
        embed_model=embed_model,
    )

    index.storage_context.persist(persist_dir=PERSIST_DIR)
    return index


def load_index():
    from llama_index.embeddings.cohere import CohereEmbedding
    from dotenv import load_dotenv
    import os

    load_dotenv()

    COHERE_API_KEY = os.getenv("COHERE_API_KEY")
    if not COHERE_API_KEY:
        raise ValueError("COHERE_API_KEY not set.")

    embed_model = CohereEmbedding(
        model="embed-english-v3.0",
        input_type="search_document",
        api_key=COHERE_API_KEY,
    )

    if not os.path.exists(PERSIST_DIR):
        return build_index()

    storage_context = StorageContext.from_defaults(
        persist_dir=PERSIST_DIR
    )

    return load_index_from_storage(
        storage_context,
        embed_model=embed_model,
    )