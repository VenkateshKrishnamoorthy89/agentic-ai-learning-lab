import os
from typing import Any, Dict, List, Optional

from dotenv import load_dotenv
from llama_index.core.llms import ChatMessage
from llama_index.llms.cohere import Cohere

load_dotenv()


class CompetitiveAnalysisAgent:
    def __init__(self, index):
        self.index = index
        self.history: List[str] = []

        api_key = os.getenv("COHERE_API_KEY")
        if not api_key:
            raise ValueError(
                "COHERE_API_KEY is not set. Create a .env file in the project root with:\n"
                "COHERE_API_KEY=your_key_here"
            )

        # Keep outputs stable and avoid overly long generations
        self.llm = Cohere(
            model="command-a-03-2025",
            api_key=api_key,
            temperature=0.2,
            max_tokens=700,
        )

        self.retriever = self.index.as_retriever(similarity_top_k=5)

        # Prompt length guardrails (characters)
        self.max_context_chars = 12000
        self.max_question_chars = 2000

    def get_history(self) -> List[str]:
        return list(self.history)

    def clear_history(self) -> None:
        self.history = []

    def _add_to_history(self, query: str) -> None:
        q = (query or "").strip()
        if q:
            self.history.append(q)

    def query(self, user_query: str) -> Dict[str, Any]:
        self._add_to_history(user_query)

        q = (user_query or "").strip()[: self.max_question_chars]

        # Retrieve
        nodes = self.retriever.retrieve(q)

        # Build context + sources
        context_chunks: List[str] = []
        sources: List[Dict[str, str]] = []

        for n in nodes:
            txt = (n.get_content() or "").strip()
            if txt:
                context_chunks.append(txt)

            md = n.metadata or {}
            sources.append(
                {
                    "competitor_name": md.get("competitor_name", "Unknown"),
                    "product_description": self._extract_field(txt, "Product Description"),
                    "marketing_strategy": self._extract_field(txt, "Marketing Strategy"),
                    "financial_summary": self._extract_field(txt, "Financial Summary"),
                    "last_updated": md.get("last_updated", ""),
                }
            )

        context = "\n\n---\n\n".join(context_chunks).strip()
        context = self._truncate(context, self.max_context_chars)

        # Primary prompt (more structured + less likely to fail)
        system_msg = (
            "You are a Competitive Analysis assistant. "
            "Answer using ONLY the provided context. "
            "If the context is insufficient, say so clearly and ask for the missing data."
        )

        user_msg = self._build_user_prompt(question=q, context=context)

        # Call Cohere Chat with retry/fallback
        answer_text = self._safe_chat(system_msg, user_msg)
        reasoning = (
            "• Retrieved the most relevant competitor records from the index.\n"
            "• Synthesized insights strictly from retrieved context.\n"
            "• If context was insufficient, requested missing details."
        )

        return {"answer": answer_text, "reasoning": reasoning, "sources": sources}

    def _safe_chat(self, system_msg: str, user_msg: str) -> str:
        """
        1) Try normal prompt
        2) If Cohere returns 422 NO_VALID_RESPONSE_GENERATED, retry with an even simpler prompt
        3) If still failing, return a user-friendly message
        """
        try:
            return self._chat(system_msg, user_msg)
        except Exception as e:
            # Retry once with a shorter/simpler instruction set
            simplified_user = self._simplify_prompt(user_msg)
            try:
                return self._chat(system_msg, simplified_user)
            except Exception:
                # Graceful fallback (don’t crash the app)
                return (
                    "I couldn't generate a valid response from the model for this request (Cohere returned a 422). "
                    "Try rephrasing the question, or ask about a single competitor/product at a time."
                )

    def _chat(self, system_msg: str, user_msg: str) -> str:
        resp = self.llm.chat(
            [
                ChatMessage(role="system", content=system_msg),
                ChatMessage(role="user", content=user_msg),
            ]
        )
        # LlamaIndex ChatResponse usually has resp.message.content
        try:
            return (resp.message.content or "").strip()
        except Exception:
            return str(resp).strip()

    def _build_user_prompt(self, question: str, context: str) -> str:
        # Avoid sending empty context blocks (can confuse some models)
        if not context:
            context = "NO_CONTEXT_FOUND"

        return f"""
QUESTION:
{question}

CONTEXT (use only this):
{context}

INSTRUCTIONS:
- Use only the context above.
- Give a clear, actionable competitive analysis answer.
- If context is missing key info, say what’s missing.

OUTPUT FORMAT:
1) Answer
2) Evidence (bullet points quoting/paraphrasing context)
""".strip()

    @staticmethod
    def _simplify_prompt(user_msg: str) -> str:
        # Remove extra formatting and keep it short
        # (Helps when the model struggles to produce a “valid response”)
        lines = user_msg.splitlines()
        keep = []
        for line in lines:
            if line.strip().lower().startswith(("question:", "context")) or line.strip():
                keep.append(line)
        simplified = "\n".join(keep)
        # Hard truncate in case the original was still too long
        return simplified[:8000]

    @staticmethod
    def _truncate(text: str, max_chars: int) -> str:
        if not text:
            return ""
        if len(text) <= max_chars:
            return text
        # Keep the most relevant part near the top; add a note
        return text[:max_chars] + "\n\n[TRUNCATED FOR LENGTH]"

    @staticmethod
    def _extract_field(text: str, field_name: str) -> str:
        if not text:
            return ""
        for line in text.splitlines():
            if line.strip().lower().startswith(field_name.lower() + ":"):
                return line.split(":", 1)[-1].strip()
        return ""