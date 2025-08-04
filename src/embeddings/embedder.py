import os
import requests
import numpy as np
from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer

load_dotenv()

API_KEY        = os.getenv("TOGETHER_API_KEY")
EMBED_MODEL    = os.getenv("TOGETHER_EMBEDDING_MODEL", "embed-v0")
BASE_URL       = "https://api.togethercomputer.com"
USE_LOCAL_ONLY = os.getenv("USE_LOCAL_ONLY", "false").lower() in ("1", "true")

class Embedder:
    def __init__(self):
        # Preload local SBERT model for fallback
        self.local = SentenceTransformer("all-MiniLM-L6-v2", device="cpu")

    def embed(self, texts: list[str]) -> np.ndarray:
        if USE_LOCAL_ONLY:
            return self.local.encode(texts, convert_to_numpy=True)
        try:
            resp = requests.post(
                f"{BASE_URL}/embed/{EMBED_MODEL}",
                json={"input": texts},
                headers={"Authorization": f"Bearer {API_KEY}"},
                timeout=5
            )
            resp.raise_for_status()
            return np.array(resp.json()["embeddings"])
        except Exception:
            return self.local.encode(texts, convert_to_numpy=True)
