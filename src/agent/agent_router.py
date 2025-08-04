from src.retrieval.retriever import Retriever

class AgentRouter:
    def __init__(self, retriever: Retriever):
        self.retriever = retriever

    def handle_query(self, query: str, session_id: str, metadata_filter: dict = None) -> str:
        q = query.strip().lower()
        if q.startswith("json") or "generate json" in q:
            full_text = self.retriever.get_all_text(metadata_filter)
            prompt = ("You are a document-parsing assistant. Extract **only** a JSON object "
                      "with keys name, title, tasks from the DOCUMENT_TEXT below:\n\n"
                      + full_text + "\n\nJSON:")
            return self.retriever.llm.predict(prompt)
        if q.startswith("summarize") or q.startswith("explain"):
            full_text = self.retriever.get_all_text(metadata_filter)
            return self.retriever.llm.predict_summary(full_text)
        return self.retriever.answer(query, session_id, metadata_filter)
