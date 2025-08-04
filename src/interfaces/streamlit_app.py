import os
import requests
import streamlit as st
from dotenv import load_dotenv

load_dotenv()
API_URL = os.getenv("API_URL", "http://localhost:8000")

st.set_page_config(page_title="PDF RAG Chatbot", layout="wide")
st.title("PDF RAG Chatbot")

# Sidebar: choose session ID
session_id = st.sidebar.text_input("Session ID", "default")

# Sidebar: PDF uploader
uploaded_pdf = st.sidebar.file_uploader("Upload PDF", type="pdf")
if uploaded_pdf is not None:
    # This block only runs *after* you select a file
    files = {"file": (uploaded_pdf.name, uploaded_pdf, "application/pdf")}
    try:
        r = requests.post(f"{API_URL}/upload", files=files, timeout=10)
        r.raise_for_status()
        st.sidebar.success(f"Uploaded {uploaded_pdf.name}")
    except Exception as e:
        st.sidebar.error(f"Upload failed: {e}")

# Display which PDFs are indexed
if os.path.isdir("data"):
    st.sidebar.write("Indexed PDFs:", os.listdir("data"))

# Initialize chat history
if "history" not in st.session_state:
    st.session_state.history = []

# Chat form
with st.form("chat_form", clear_on_submit=False):
    user_query = st.text_input("Your question:")
    submit     = st.form_submit_button("Send")

if submit and user_query:
    st.session_state.history.append(("You", user_query))
    payload = {"query": user_query, "session_id": session_id}
    try:
        resp = requests.post(f"{API_URL}/chat", json=payload, timeout=60)
        resp.raise_for_status()
        answer = resp.json().get("response", "")
    except Exception as e:
        answer = f"Error calling API: {e}"
    st.session_state.history.append(("Bot", answer))

# Render the conversation
for speaker, text in st.session_state.history:
    if speaker == "You":
        st.markdown(f"**You:** {text}")
    else:
        st.markdown(f"**Bot:** {text}")
