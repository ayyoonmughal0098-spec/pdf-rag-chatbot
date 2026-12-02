import streamlit as st
import fitz
import re
from google import genai

st.set_page_config(page_title="PDF Chatbot - Ayyoon Mumtaz")
st.title("📄 PDF Q&A Chatbot with RAG")
st.write("Upload your PDF, then ask questions from it!")

# --- Gemini Client ---
# This uses the key from .streamlit/secrets.toml
client = genai.Client(api_key=st.secrets["GEMINI_API_KEY"])

# Use this model - old models are closed for new users
MODEL_NAME = "gemini-3.5-flash-lite"

def get_text_from_pdf(pdf_file):
    doc = fitz.open(stream=pdf_file.read(), filetype="pdf")
    text = ""
    for page in doc:
        text += page.get_text() + "\n"
    return text

def make_chunks(text, chunk_size=800):
    return [text[i:i+chunk_size] for i in range(0, len(text), chunk_size)]

def find_best_chunk(question, chunks):
    q_words = set(re.findall(r'\w+', question.lower()))
    best_chunk = chunks[0]
    best_score = -1
    for chunk in chunks:
        score = len(q_words & set(re.findall(r'\w+', chunk.lower())))
        if score > best_score:
            best_score = score
            best_chunk = chunk
    return best_chunk

if "chunks" not in st.session_state:
    st.session_state.chunks = []

uploaded_file = st.file_uploader("Upload PDF", type=["pdf"])

if uploaded_file is not None:
    if st.button("Process PDF"):
        with st.spinner("Reading PDF..."):
            text = get_text_from_pdf(uploaded_file)
            st.session_state.chunks = make_chunks(text)
        st.success(f"Done! {len(st.session_state.chunks)} chunks created.")

if len(st.session_state.chunks) > 0:
    question = st.text_input("Write your question:")
    if st.button("Get Answer") and question:
        with st.spinner("Finding answer..."):
            try:
                best_chunk = find_best_chunk(question, st.session_state.chunks)
                prompt = f"Answer in SHORT (4-5 lines) only from this paragraph:\n\n{best_chunk}\n\nQuestion: {question}"
                response = client.models.generate_content(
                    model=MODEL_NAME,
                    contents=prompt
                )
                st.write("### Answer:")
                st.write(response.text)
            except Exception as e:
                st.error(f"Error: {e}")