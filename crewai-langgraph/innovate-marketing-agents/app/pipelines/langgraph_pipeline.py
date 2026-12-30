from __future__ import annotations

from dataclasses import dataclass
from typing import TypedDict, List, Dict, Optional, Any

from langgraph.graph import StateGraph, END

from app.tools.search import web_search, extract_candidate_keywords, SearchResult
from app.tools.llm import generate_text
from app.utils.eval import evaluate_content


class ContentState(TypedDict, total=False):
    topic: str
    platform: str  # blog | social | website
    audience: str
    goal: str
    tone: str
    brand_guidelines: str
    human_feedback: str

    # research artifacts
    search_query: str
    sources: List[Dict[str, str]]
    keywords: List[str]

    outline: str
    draft: str
    seo_pack: str
    verified: bool
    verification_notes: List[str]
    final: str

    eval: Dict[str, Any]


def node_topic_selector(state: ContentState) -> ContentState:
    """
    Dynamic topic choice: if the user enters a broad niche, we refine into a topical angle.
    """
    topic = state["topic"].strip()
    q = f"{topic} trends 2026"
    results = web_search(q, max_results=5)
    keywords = extract_candidate_keywords(topic, results)

    # Simple refinement: take top keyword and propose an angle
    angle = keywords[0] if keywords else topic
    refined = f"{topic}: focusing on {angle}"

    return {
        "search_query": q,
        "sources": [{"title": r.title, "url": r.url, "snippet": r.snippet} for r in results],
        "keywords": keywords,
        "topic": refined,
    }


def node_researcher(state: ContentState) -> ContentState:
    topic = state["topic"]
    platform = state["platform"]
    q = f"best practices {topic} {platform} SEO keywords"
    results = web_search(q, max_results=6)
    more_kw = extract_candidate_keywords(topic, results)

    # Merge keywords, keep unique order
    seen = set()
    merged = []
    for k in (state.get("keywords") or []) + more_kw:
        if k not in seen:
            merged.append(k)
            seen.add(k)

    return {
        "search_query": q,
        "sources": (state.get("sources") or []) + [{"title": r.title, "url": r.url, "snippet": r.snippet} for r in results],
        "keywords": merged[:15],
    }


def node_writer(state: ContentState) -> ContentState:
    topic = state["topic"]
    platform = state["platform"]
    tone = state.get("tone", "professional")
    audience = state.get("audience", "technology startup marketers")
    goal = state.get("goal", "educate and convert")
    brand = state.get("brand_guidelines", "")
    keywords = state.get("keywords") or []
    sources = state.get("sources") or []

    citations = "\n".join([f"- {s['title']} — {s['url']}" for s in sources[:6]]) or "- (No sources found)"
    kw_line = ", ".join(keywords[:10])

    prompt = f"""
Write {platform} marketing content for a tech startup client.

TOPIC: {topic}
AUDIENCE: {audience}
GOAL: {goal}
TONE/STYLE: {tone}
BRAND GUIDELINES (must follow): {brand}

SEO KEYWORDS to weave naturally (no stuffing): {kw_line}

RESEARCH SOURCES (for context; do not copy text verbatim; cite as 'Source: <url>' where relevant):
{citations}

OUTPUT FORMAT (Markdown):
- Start with: # <Compelling Title>
- Include a section: **Meta Description:** <150-160 chars>
- Then content:
  - If platform=blog: 800-1200 words, headings (##), bullet points where useful, and a short conclusion.
  - If platform=social: 1-2 short posts with hooks + CTA + 3-6 hashtags.
  - If platform=website: hero headline + subheadline + 3 benefit bullets + 1 CTA section.
- Include a final section: **References:** with 3-6 links (from provided sources).
"""
    draft = generate_text(prompt, temperature=0.7, max_tokens=1400).text
    return {"draft": draft}


def node_seo_optimizer(state: ContentState) -> ContentState:
    draft = state["draft"]
    keywords = state.get("keywords") or []
    platform = state["platform"]

    prompt = f"""
You are an SEO specialist.

Given the draft content below, do the following:
1) Propose a better SEO title (<=60 chars) and slug.
2) Improve the meta description (<=160 chars).
3) Suggest primary + secondary keywords from this list: {", ".join(keywords[:12])}
4) Provide on-page improvements specific to platform={platform}:
   - internal link ideas, FAQs (if blog), hashtag set (if social), CTA optimization (if website)
5) Return an updated version of the content (Markdown) with natural keyword placement and no keyword stuffing.

DRAFT:
{draft}
"""
    seo = generate_text(prompt, temperature=0.4, max_tokens=1300).text
    return {"seo_pack": seo}


def node_verifier(state: ContentState) -> ContentState:
    """
    Verification process: heuristic checks + ask LLM to self-critique and flag dubious claims.
    """
    content = state.get("seo_pack") or state.get("draft") or ""
    sources = state.get("sources") or []
    keywords = state.get("keywords") or []

    # Heuristic evaluation
    ev = evaluate_content(content, keywords=keywords)
    notes = list(ev.notes)

    # LLM self-check (lightweight)
    citations = "\n".join([f"- {s['url']}" for s in sources[:8]]) or "(No sources)"
    prompt = f"""
You are a careful editor. Review the content and flag:
- any claims that look too specific without support,
- any obvious inaccuracies,
- any biased or overly absolute statements,
- missing references.

Then output:
- VERDICT: PASS or NEEDS_REVISION
- NOTES: bullet list (max 8)
- SUGGESTED FIXES: bullet list (max 8)

KNOWN SOURCES:
{citations}

CONTENT:
{content}
"""
    critique = generate_text(prompt, temperature=0.2, max_tokens=700).text

    verdict = "PASS" in critique.upper() and "NEEDS_REVISION" not in critique.upper()
    # Combine notes
    if not verdict:
        notes.append("Verifier requested revision.")
    state_eval = {"relevance": ev.relevance_score, "quality": ev.quality_score, "notes": notes, "verifier": critique}

    return {
        "verified": bool(verdict and ev.quality_score >= 0.45),
        "verification_notes": notes,
        "eval": state_eval,
    }


def node_feedback_applier(state: ContentState) -> ContentState:
    """
    Human-in-the-loop: apply editor feedback to improve the content.
    """
    feedback = (state.get("human_feedback") or "").strip()
    content = state.get("seo_pack") or state.get("draft") or ""
    if not feedback:
        return {"final": content}

    prompt = f"""
Apply the human editor feedback to the content.
- Keep the same platform and overall structure.
- Improve clarity, factual caution, and SEO.
- Do not invent statistics; if you add numbers, mark them as examples.

HUMAN FEEDBACK:
{feedback}

CONTENT:
{content}

Return the updated content in Markdown.
"""
    revised = generate_text(prompt, temperature=0.4, max_tokens=1300).text
    return {"final": revised}


def _needs_revision(state: ContentState) -> str:
    # Loop once for revisions if verifier failed and human feedback exists
    if not state.get("verified", False) and (state.get("human_feedback") or "").strip():
        return "rewrite"
    return "finalize"


def build_graph():
    g = StateGraph(ContentState)

    g.add_node("topic_selector", node_topic_selector)
    g.add_node("researcher", node_researcher)
    g.add_node("writer", node_writer)
    g.add_node("seo", node_seo_optimizer)
    g.add_node("verifier", node_verifier)
    g.add_node("feedback", node_feedback_applier)

    g.set_entry_point("topic_selector")
    g.add_edge("topic_selector", "researcher")
    g.add_edge("researcher", "writer")
    g.add_edge("writer", "seo")
    g.add_edge("seo", "verifier")

    g.add_conditional_edges("verifier", _needs_revision, {"rewrite": "writer", "finalize": "feedback"})
    g.add_edge("feedback", END)

    return g.compile()


def run_langgraph(
    *,
    topic: str,
    platform: str,
    audience: str,
    goal: str,
    tone: str,
    brand_guidelines: str,
    human_feedback: str = "",
) -> Dict[str, Any]:
    app = build_graph()
    init: ContentState = {
        "topic": topic,
        "platform": platform,
        "audience": audience,
        "goal": goal,
        "tone": tone,
        "brand_guidelines": brand_guidelines,
        "human_feedback": human_feedback,
    }
    final_state = app.invoke(init)
    # Choose best available final content
    content = final_state.get("final") or final_state.get("seo_pack") or final_state.get("draft") or ""
    return {"content": content, "trace": final_state}
