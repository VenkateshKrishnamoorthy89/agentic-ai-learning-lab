from __future__ import annotations

import argparse

from app.pipelines.langgraph_pipeline import run_langgraph
from app.pipelines.crewai_pipeline import run_crewai
from app.utils.io import save_output


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--engine", choices=["langgraph", "crewai"], default="langgraph")
    p.add_argument("--topic", required=True)
    p.add_argument("--platform", choices=["blog", "social", "website"], default="blog")
    p.add_argument("--audience", default="Marketing leaders at technology startups")
    p.add_argument("--goal", default="Educate and convert")
    p.add_argument("--tone", default="professional")
    p.add_argument("--brand_guidelines", default="- Be clear and practical.\n- Avoid exaggerated claims.")
    p.add_argument("--human_feedback", default="")
    args = p.parse_args()

    if args.engine == "langgraph":
        out = run_langgraph(
            topic=args.topic,
            platform=args.platform,
            audience=args.audience,
            goal=args.goal,
            tone=args.tone,
            brand_guidelines=args.brand_guidelines,
            human_feedback=args.human_feedback,
        )
    else:
        out = run_crewai(
            topic=args.topic,
            platform=args.platform,
            audience=args.audience,
            goal=args.goal,
            tone=args.tone,
            brand_guidelines=args.brand_guidelines,
            human_feedback=args.human_feedback,
        )

    md_path, json_path = save_output(engine=args.engine, platform=args.platform, content_md=out["content"], trace=out["trace"])
    print("Saved:", md_path)
    print("Trace:", json_path)


if __name__ == "__main__":
    main()
