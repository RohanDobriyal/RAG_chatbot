# PDF RAG Chatbot (Together API Edition)

## Setup

1. Copy `.env.example` to `.env` and fill in your Together API key.
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. Place your PDFs in the `data/` folder or upload them via the UI.

## Running

1. Start the FastAPI server:
   ```bash
   uvicorn src.interfaces.api:app --reload --port 8000
   ```
2. In another terminal, launch the Streamlit UI:
   ```bash
   streamlit run src/interfaces/streamlit_app.py
   ```

## Usage

- **Upload PDF** via sidebar.
- **Ask questions** in the main pane.
- **JSON extraction**: prefix query with "json" or "generate json".
- **Summarization**: prefix query with "summarize" or "explain".
