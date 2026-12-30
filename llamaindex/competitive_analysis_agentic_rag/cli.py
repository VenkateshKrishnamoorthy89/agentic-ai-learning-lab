import os
from src.config import get_config
from src.preprocess import load_competitor_csv
from src.indexing import load_or_build_index
from src.agent import CompetitiveAnalysisAgent

def main() -> None:
    config = get_config()
    df = load_competitor_csv(os.path.join("data", "competitors.csv"))
    index = load_or_build_index(df, config=config, storage_dir=config.storage_dir, force_rebuild=False)
    agent = CompetitiveAnalysisAgent(index=index)

    print("Competitive Analysis Agent (Agentic RAG + ReAct). Type 'history' or 'exit'.\n")
    while True:
        q = input("You: ").strip()
        if not q:
            continue
        if q.lower() in {"exit", "quit"}:
            break
        if q.lower() == "history":
            for h in agent.get_recent_history(5):
                print("\n---")
                print("Q:", h["query"])
                print("A:", h["answer"][:600] + ("..." if len(h["answer"]) > 600 else ""))
            print("\n")
            continue
        if q.lower() == "clear":
            agent.clear_history()
            print("History cleared.\n")
            continue

        result = agent.reason_and_act(q)
        print("\nAnswer:\n", result.answer, "\n")
        print("Reasoning steps:")
        for s in result.reasoning_steps:
            print(" -", s)
        print("\n")

if __name__ == "__main__":
    main()
