# src/retrieval/retriever.py
from src.generation.llm_predictor import LLMPredictor

class Retriever:
    def __init__(self, store):
        self.store = store
        self.llm   = LLMPredictor()

    def answer(self, query, top_k=5):
        hits = self.store.search(query, top_k=top_k)
        # build prompt with actual text
        snippet_text = "\n\n".join(
            f"Source: {m['source']} (page {m['page']})\n\n{text}"
            for text,m in hits
        )
        prompt = (
            "You are an assistant that answers questions based only on the following PDF excerpts.\n\n"
            f"{snippet_text}\n\n"
            f"Question: {query}\n"
            "Answer:"
        )
        return self.llm.predict(prompt)
