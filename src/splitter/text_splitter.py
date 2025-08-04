class TextSplitter:
    def __init__(self, chunk_size: int = 1000, chunk_overlap: int = 200):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

    def split_documents(self, documents: list):
        chunks, metadatas = [], []
        for doc in documents:
            words = doc["text"].split()
            idx = 0
            while idx < len(words):
                chunk = " ".join(words[idx : idx + self.chunk_size])
                chunks.append(chunk)
                metadatas.append(doc["metadata"])
                idx += self.chunk_size - self.chunk_overlap
        return chunks, metadatas
