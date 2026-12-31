# Agentic AI Learning Lab

Eight Python applications for document analysis, customer support, research, content operations, and engineering review. Each application has its own requirements and a Streamlit interface.

## Start here

- [TechTrend Support Agent](langgraph/techtrend-support-agent/README.md) — see LangGraph orchestration and SQLite conversation state using the default mock mode.
- [Competitive Analysis Agent](llamaindex/competitive_analysis_agentic_rag/README.md) — explore agentic retrieval, a vector index and supporting sources with authorized data and a Cohere key.
- [Feedback Analysis and Ticketing](multi-agent-app/feedback-multiagent-app/README.md) — follow multi-agent processing, a synthetic input generator, rule-based fallback and human review.

## Application catalog

| Application | Business use case | Stack |
| --- | --- | --- |
| [Legal Document Review](langchain/legal_doc_review_app/README.md) | Search contract clauses and summarize PDFs | LangChain, Gemini, FAISS |
| [TechTrend Support Agent](langgraph/techtrend-support-agent/README.md) | Route support requests and retain conversation context | LangGraph, OpenAI, SQLite |
| [Competitive Analysis Agent](llamaindex/competitive_analysis_agentic_rag/README.md) | Query competitor records with supporting sources | LlamaIndex, Cohere, agentic RAG |
| [Support Triage Assistant](agno/agno-support-triage-app/README.md) | Prioritize cases and draft replies from support policies | Agno, OpenAI, hybrid retrieval |
| [Marketing Content Agents](crewai-langgraph/innovate-marketing-agents/README.md) | Research, draft, and review campaign content | CrewAI, LangGraph |
| [MediSyn Research Workspace](autogen/medisyn-autogen-app/README.md) | Draft research summaries and retain approved artifacts | AutoGen AgentChat, Gemini, SQLite |
| [TechBit Code Review Assistant](langsmith/code-review-assistant/README.md) | Review Python snippets and trace model calls | LangChain, Gemini, LangSmith |
| [Feedback Analysis and Ticketing](multi-agent-app/feedback-multiagent-app/README.md) | Convert product feedback into reviewable tickets | CrewAI, LangChain, OpenAI |

## Local setup

Open an application directory, create a virtual environment using the documented Python version, and install its `requirements.txt`. Follow that application's launch instructions and use the [environment variable template](.env.example) as a reference. Set values in your shell or in an application-local `.env` where supported. Bring authorized input files where needed. The feedback app includes a synthetic data generator.

## Validation

Offline checks parsed 54 Python files and four TOML files, inspected eight requirements manifests, and verified README links and referenced launch scripts. The repository hygiene and secret-pattern checks passed. No notebooks or exported workflows are included. Dependencies, application runtime, provider calls, and deployment were not exercised.

The author built these applications with ChatGPT assistance as part of a course training. 
