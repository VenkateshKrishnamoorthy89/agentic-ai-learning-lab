from __future__ import annotations

from typing import Dict, Any, Type
from dataclasses import asdict
import re

from crewai import Agent, Task, Crew, Process
from pydantic import BaseModel, Field

# BaseTool import (CrewAI version differences)
try:
    from crewai.tools import BaseTool
except Exception:
    from crewai_tools import BaseTool  # fallback

from app.tools.search import web_search, extract_candidate_keywords
from app.utils.eval import evaluate_content


# -------------------------------------------------------------------
# Custom CrewAI Tool Wrapper (Pydantic v2 compliant)
# -------------------------------------------------------------------

class SearchToolInput(BaseModel):
    query: str = Field(..., description="Search query string")


class WebSearchTool(BaseTool):
    name: str = "web_search"
    description: str = (
        "Search the web for credible sources and extract candidate SEO keywords."
    )
    # ✅ Pydantic v2 requires type annotation for overrides
    args_schema: Type[BaseModel] = SearchToolInput

    def __init__(self, topic: str):
        super().__init__()
        self._topic = topic

    def _run(self, query: str) -> str:
        results = web_search(query, max_results=6)
        keywords = extract_candidate_keywords(self._topic, results)

        formatted = "\n".join(
            [f"- {r.title} ({r.url}) :: {r.snippet}" for r in results]
        )

        return (
            f"QUERY: {query}\n"
            f"KEYWORDS: {', '.join(keywords[:12])}\n"
            f"RESULTS:\n{formatted}"
        )


# -------------------------------------------------------------------
# Main CrewAI Pipeline
# -------------------------------------------------------------------

def run_crewai(
    *,
    topic: str,
    platform: str,
    audience: str,
    goal: str,
    tone: str,
    brand_guidelines: str,
    human_feedback: str = "",
) -> Dict[str, Any]:

    search_tool = WebSearchTool(topic)

    # ---------------- Agents ----------------

    researcher = Agent(
        role="Topic Researcher",
        goal="Find trending angles, credible sources, and SEO keywords for the given client topic.",
        backstory="You are a diligent researcher at a fast-moving marketing agency specializing in tech startups.",
        verbose=False,
        allow_delegation=False,
        tools=[search_tool],  # ✅ BaseTool instance
    )

    writer = Agent(
        role="Content Writer",
        goal="Write high-quality, original marketing content that matches the platform and brand tone.",
        backstory="You are a senior copywriter who balances clarity, persuasion, and authenticity.",
        verbose=False,
        allow_delegation=False,
        tools=[],
    )

    seo = Agent(
        role="SEO Specialist",
        goal="Optimize content for search visibility with clean titles, meta descriptions, and natural keyword placement.",
        backstory="You have years of hands-on SEO experience helping startups rank on competitive terms.",
        verbose=False,
        allow_delegation=False,
        tools=[],
    )

    verifier = Agent(
        role="Verifier / Editor",
        goal="Reduce errors and bias: flag unsupported claims, ensure references exist, and request revisions if needed.",
        backstory="You are an editor trained to avoid hallucinations and overconfident language.",
        verbose=False,
        allow_delegation=False,
        tools=[],
    )

    # ---------------- Tasks ----------------

    research_task = Task(
        description=(
            "Research the topic and produce:\n"
            "1) 10-15 SEO keywords\n"
            "2) 4-6 credible source links\n"
            "3) A recommended angle for the content\n"
            f"Topic: {topic}\nPlatform: {platform}\nAudience: {audience}\n"
            f"Goal: {goal}\nTone: {tone}\n"
        ),
        expected_output="A structured research brief with keywords, sources, and angle.",
        agent=researcher,
    )

    writing_task = Task(
        description=(
            "Using the research brief, write the content in Markdown.\n"
            "Must follow output formatting rules:\n"
            "- Start with # Title\n"
            "- Include **Meta Description:** <=160 chars\n"
            "- Provide platform-appropriate structure (blog/social/website)\n"
            f"Brand guidelines:\n{brand_guidelines}\n"
        ),
        expected_output="A complete first draft in Markdown.",
        agent=writer,
        context=[research_task],
    )

    seo_task = Task(
        description=(
            "Optimize the draft for SEO:\n"
            "- Improve title + meta description\n"
            "- Natural keyword placement (no stuffing)\n"
            "- Add References section with links\n"
        ),
        expected_output="An SEO-optimized version of the content in Markdown.",
        agent=seo,
        context=[writing_task, research_task],
    )

    verify_task = Task(
        description=(
            "Verify the SEO-optimized content:\n"
            "- Flag unsupported claims\n"
            "- Ensure references exist\n"
            "- Remove biased or absolute language\n"
            "- Incorporate human feedback if provided\n\n"
            f"Human feedback:\n{human_feedback}\n\n"
            "Output:\n- Final Markdown content\n"
            "- A short checklist of improvements made"
        ),
        expected_output="Final content + checklist.",
        agent=verifier,
        context=[seo_task, research_task],
    )

    # ---------------- Crew ----------------

    crew = Crew(
        agents=[researcher, writer, seo, verifier],
        tasks=[research_task, writing_task, seo_task, verify_task],
        process=Process.sequential,
        verbose=False,
    )

    result = crew.kickoff()

    # ---------------- Trace + Evaluation ----------------

    trace: Dict[str, Any] = {
        "topic": topic,
        "platform": platform,
        "audience": audience,
        "goal": goal,
        "tone": tone,
        "brand_guidelines": brand_guidelines,
        "human_feedback": human_feedback,
        "crewai_result": str(result),
    }

    keywords = []
    try:
        match = re.search(r"KEYWORDS?:\s*(.+)", str(result), flags=re.I)
        if match:
            keywords = [k.strip() for k in match.group(1).split(",") if k.strip()]
    except Exception:
        pass

    ev = evaluate_content(str(result), keywords=keywords[:12] if keywords else [])
    trace["eval"] = asdict(ev)

    return {"content": str(result), "trace": trace}