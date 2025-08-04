import argparse
from src.agent.agent_router import AgentRouter
from src.loaders.pdf_loader import PDFLoader
from src.splitter.text_splitter import TextSplitter
from src.embeddings.embedder import Embedder
from src.vectorstore.faiss_store import FAISSStore
from src.generation.llm_predictor import LLMPredictor
from src.memory.conversation_memory import ConversationMemory
from src.retrieval.retriever import Retriever

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--query", required=True)
    parser.add_argument("--session_id", default="default")
    args = parser.parse_args()

    loader    = PDFLoader("data/")
    splitter  = TextSplitter()
    embedder  = Embedder()
    store     = FAISSStore(embedder)
    llm       = LLMPredictor()
    memory    = ConversationMemory()
    retriever = Retriever(store, llm, memory)
    agent     = AgentRouter(retriever)

    result = agent.handle_query(args.query, args.session_id)
    print(result)

if __name__ == "__main__":
    main()
