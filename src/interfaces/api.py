import os
import shutil
from typing import Optional
from fastapi import FastAPI, UploadFile, File
from pydantic import BaseModel

from src.loaders.pdf_loader import PDFLoader
from src.splitter.text_splitter import TextSplitter
from src.embeddings.embedder import Embedder
from src.vectorstore.faiss_store import FAISSStore
from src.generation.llm_predictor import LLMPredictor
from src.memory.conversation_memory import ConversationMemory
from src.retrieval.retriever import Retriever
from src.agent.agent_router import AgentRouter

app = FastAPI()
BASE_DIR = os.path.dirname(os.path.dirname(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
os.makedirs(DATA_DIR, exist_ok=True)

loader    = PDFLoader(DATA_DIR)
splitter  = TextSplitter()
embedder  = Embedder()
store     = FAISSStore(embedder)

@app.on_event("startup")
def startup_indexing():
    try:
        docs        = loader.load_all()
        chunks, metas = splitter.split_documents(docs)
        store.add(chunks, metas)
        print("Initial indexing completed.")
    except Exception as e:
        print(f"Warning: initial indexing failed: {e}")

llm       = LLMPredictor()
memory    = ConversationMemory()
retriever = Retriever(store, llm, memory)
agent     = AgentRouter(retriever)

@app.post("/upload")
async def upload_pdf(file: UploadFile = File(...)):
    dest = os.path.join(DATA_DIR, file.filename)
    with open(dest, "wb") as f:
        shutil.copyfileobj(file.file, f)
    try:
        docs, metas = loader.load_all(), None
        chunks, metas = splitter.split_documents(docs)
        store.add(chunks, metas)
    except Exception as e:
        return {"error": f"Indexing failed: {e}"}
    return {"filename": file.filename}

class ChatRequest(BaseModel):
    query: str
    session_id: str
    source: Optional[str] = None
    page: Optional[int] = None

@app.post("/chat")
def chat(req: ChatRequest):
    filt = {}
    if req.source:
        filt["source"] = req.source
    if req.page is not None:
        filt["page"] = req.page
    answer = agent.handle_query(req.query, req.session_id, filt or None)
    return {"response": answer}

@app.get("/memory/{session_id}")
def get_memory(session_id: str):
    return {"session_id": session_id, "history": memory.histories.get(session_id, [])}
