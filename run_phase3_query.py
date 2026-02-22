from src.utils.io import read_yaml
from src.rag.retrieve import load_rag_artifacts, retrieve
from src.rag.answer import answer_with_citations

import src.rag.retrieve as r
print("USING RETRIEVE FROM:", r.__file__)


def main():
    cfg = read_yaml("configs/phase3_rag.yaml")
    chunks, emb, bm25, faiss_index, model = load_rag_artifacts(cfg)

    while True:
        q = input("\nAsk a question (or type 'exit'): ").strip()
        if q.lower() in ("exit", "quit"):
            break

        evidence = retrieve(cfg, q, chunks, bm25, faiss_index, model)
        result = answer_with_citations(q, evidence)

        print("\nANSWER:")
        print(result["answer"])
        print("\nCITATIONS:", ", ".join(result["citations"]))
        print("\nTOP EVIDENCE:")
        for e in evidence[:3]:
            print(f"- [{e['doc_id']}#{e['chunk_id']}] score={e['score']:.3f}  {e['text'][:220]}...")

if __name__ == "__main__":
    main()
