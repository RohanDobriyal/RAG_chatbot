import os
import pickle
import faiss

class FAISSStore:
    def __init__(self, embedder, index_path: str = "faiss.index"):
        self.embedder   = embedder
        self.index_path = index_path
        self.meta_path  = "store_meta.pkl"

        # 768 is the dimensionality of Together embed-v0
        # (if you permanently switch to a 384-dim local model, set 384 here)
        self.dim = 768  

        rebuild = False
        if os.path.exists(self.index_path):
            try:
                idx = faiss.read_index(self.index_path)
                if idx.d != self.dim:
                    os.remove(self.index_path)
                    os.remove(self.meta_path)
                    rebuild = True
                else:
                    self.index = idx
                    with open(self.meta_path, "rb") as f:
                        self.texts, self.metadatas = pickle.load(f)
            except:
                rebuild = True
        else:
            rebuild = True

        if rebuild:
            self.index     = faiss.IndexFlatL2(self.dim)
            self.texts     = []
            self.metadatas = []

    def add(self, texts: list, metadatas: list):
        embs = self.embedder.embed(texts)
        if embs.shape[1] != self.dim:
            self.dim      = embs.shape[1]
            self.index    = faiss.IndexFlatL2(self.dim)
            self.texts    = []
            self.chunks = [] 
            self.metadatas= []
        self.index.add(embs)
        self.texts.extend(texts)
        self.metadatas.extend(metadatas)
        faiss.write_index(self.index, self.index_path)
        with open(self.meta_path, "wb") as f:
            pickle.dump((self.texts, self.metadatas), f)

    def search(self, query: str, top_k: int = 5, metadata_filter: dict = None):
        q_emb = self.embedder.embed([query])
        D, I = self.index.search(q_emb, top_k)
        results = []
        for idx in I[0]:
            meta = self.metadatas[idx]
            if metadata_filter and not all(meta.get(k) == v for k, v in metadata_filter.items()):
                continue
            results.append({"text": self.texts[idx], "metadata": meta})
        return results

    def get_all_text(self, metadata_filter: dict = None) -> str:
        lines = []
        for txt, meta in zip(self.texts, self.metadatas):
            if metadata_filter and not all(meta.get(k)==v for k,v in metadata_filter.items()):
                continue
            lines.append(txt)
        return "\n".join(lines)
