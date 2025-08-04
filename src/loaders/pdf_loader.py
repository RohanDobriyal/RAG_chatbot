import os
import pdfplumber

class PDFLoader:
    def __init__(self, folder_path: str):
        self.folder_path = folder_path

    def load_all(self):
        documents = []
        for fname in os.listdir(self.folder_path):
            if not fname.lower().endswith(".pdf"):
                continue
            path = os.path.join(self.folder_path, fname)
            with pdfplumber.open(path) as pdf:
                for i, page in enumerate(pdf.pages, start=1):
                    text = page.extract_text() or ""
                    documents.append({
                        "text": text,
                        "metadata": {"source": fname, "page": i}
                    })
        return documents
