import os
import shutil
import urllib.request
import zipfile
from dotenv import load_dotenv
from langchain_community.document_loaders import PyMuPDFLoader
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import (
    ChatPromptTemplate,
    HumanMessagePromptTemplate,
    SystemMessagePromptTemplate,
)
from langchain_ollama import ChatOllama
import streamlit as st

# Load environment variables
load_dotenv("./../.env")

# Streamlit Page Setup
st.set_page_config(page_title="GitHub RAG Assistant", layout="wide")
st.title("📄 GitHub RAG Dataset Manager & Q&A")

# Download Configurations
ZIP_URL = "https://github.com"
EXTRACT_DIR = "ollama_train_extracted"
DATASET_SUBDIR = os.path.join(
    EXTRACT_DIR,
    "ollama_train-65dd176885ca8995d9a8e2f8a5d458a3ad3b1a3c",
    "rag-dataset",
)


# Chunked download helper to handle network fluctuations
def download_github_zip_robust():
  if not os.path.exists(EXTRACT_DIR):
    # Ensure a clean extraction workspace
    if os.path.exists("repo.zip"):
      os.remove("repo.zip")

    with st.spinner("Downloading dataset archive directly from GitHub..."):
      try:
        # Request configuration with standard User-Agent headers
        req = urllib.request.Request(
            ZIP_URL, headers={"User-Agent": "Mozilla/5.0"}
        )
        with (
            urllib.request.urlopen(req) as response,
            open("repo.zip", "wb") as out_file,
        ):
          # Stream download in small 1MB chunks to prevent IncompleteRead exceptions
          while True:
            chunk = response.read(1024 * 1024)
            if not chunk:
              break
            out_file.write(chunk)

        # Unpack the downloaded package
        with zipfile.ZipFile("repo.zip", "r") as zip_ref:
          zip_ref.extractall(EXTRACT_DIR)

        # Delete the zip archive artifact safely
        os.remove("repo.zip")

      except Exception as e:
        # If chunked download breaks, fallback to creating directory manually for uploads
        st.error(
            f"Network Error: Unable to fetch repository zip file: {e}. Create"
            " empty workspace instead."
        )
        os.makedirs(DATASET_SUBDIR, exist_ok=True)
        if os.path.exists("repo.zip"):
          os.remove("repo.zip")


# Initialize Session State tracking for files
download_github_zip_robust()
if "pdf_files" not in st.session_state:
  initial_files = []
  if os.path.exists(DATASET_SUBDIR):
    for root, dirs, files in os.walk(DATASET_SUBDIR):
      for file in files:
        if file.endswith(".pdf"):
          initial_files.append(os.path.join(root, file))
  st.session_state.pdf_files = initial_files

# Layout: Split UI into Sidebar (File Manager) and Main Content (Q&A)
sidebar = st.sidebar
sidebar.header("📁 Dataset File Manager")

# 1. Option to Add Files
uploaded_files = sidebar.file_uploader(
    "Upload new PDFs to dataset", type=["pdf"], accept_multiple_files=True
)
if uploaded_files:
  os.makedirs(DATASET_SUBDIR, exist_ok=True)
  for uploaded_file in uploaded_files:
    save_path = os.path.join(DATASET_SUBDIR, uploaded_file.name)
    if save_path not in st.session_state.pdf_files:
      with open(save_path, "wb") as f:
        f.write(uploaded_file.getbuffer())
      st.session_state.pdf_files.append(save_path)
      sidebar.success(f"Added: {uploaded_file.name}")
      st.rerun()

# 2. Display Files & Option to Remove
sidebar.subheader("Active Document List")
if not st.session_state.pdf_files:
  sidebar.info("No PDF files in the current active dataset.")
else:
  files_to_remove = []
  for filepath in st.session_state.pdf_files:
    filename = os.path.basename(filepath)
    col1, col2 = sidebar.columns([0.8, 0.2])
    col1.text(f"📄 {filename}")
    if col2.button("❌", key=filepath):
      files_to_remove.append(filepath)

  if files_to_remove:
    for filepath in files_to_remove:
      st.session_state.pdf_files.remove(filepath)
      if os.path.exists(filepath):
        os.remove(filepath)
    st.rerun()

# --- Main Window: RAG Document Parsing & Q&A ---


def process_active_docs(file_list):
  docs = []
  for pdf in file_list:
    if os.path.exists(pdf):
      try:
        loader = PyMuPDFLoader(pdf)
        docs.extend(loader.load())
      except Exception as parse_error:
        st.warning(f"Skipping corrupted or empty file {pdf}: {parse_error}")
  return docs


def format_docs(docs):
  return "\n\n".join([x.page_content for x in docs])


with st.spinner("Processing document corpus..."):
  active_docs = process_active_docs(st.session_state.pdf_files)
  context = format_docs(active_docs)

st.info(
    f"Current Corpus: {len(st.session_state.pdf_files)} active files across"
    f" {len(active_docs)} total pages."
)

# User Query Inputs
question = st.text_input("Ask a question about your documents:", "How to maintain car?")
words = st.slider("Max words in response:", min_value=10, max_value=200, value=50)

if st.button("Generate Answer"):
  if not context.strip():
    st.warning(
        "The active context is empty! Please upload or add PDF files to ask"
        " questions."
    )
  else:
    with st.spinner("Ollama is thinking..."):
      base_url = "http://localhost:11434"
      model = "llama3.2:latest"
      llm = ChatOllama(base_url=base_url, model=model)

      system_template = (
          "You are helpful AI assistant who answer user question based on the "
          "provided context. Do not answer in more than {words} words"
      )
      system = SystemMessagePromptTemplate.from_template(system_template)

      human_template = (
          "Answer user question based on the provided context ONLY! If you do"
          " not know the answer, just say I don t know .\n\n### Context:"
          " {context}\n\n### Question: {question}\n\n### Answer:"
      )
      prompt_template = HumanMessagePromptTemplate.from_template(human_template)

      messages = [system, prompt_template]
      template = ChatPromptTemplate(messages)

      try:
        qna_chain = template | llm | StrOutputParser()
        response = qna_chain.invoke(
            {"context": context, "question": question, "words": words}
        )
        st.markdown("### Answer")
        st.write(response)
      except Exception as llm_error:
        st.error(
            f"Ollama execution failed: {llm_error}. Ensure your local model is"
            " running."
        )
