from collections import defaultdict

class ConversationMemory:
    def __init__(self):
        self.histories = defaultdict(list)

    def get(self, session_id: str) -> str:
        return "\n".join(f"User: {q}\nAssistant: {a}" for q,a in self.histories.get(session_id, []))

    def add(self, session_id: str, query: str, response: str):
        self.histories[session_id].append((query, response))
