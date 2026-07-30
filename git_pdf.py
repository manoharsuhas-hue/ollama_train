import os
from dotenv import load_dotenv
from git import Repo  # Make sure to run: pip install GitPython
from langchain_community.document_loaders import PyMuPDFLoader
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import (
    ChatPromptTemplate,
    HumanMessagePromptTemplate,
    SystemMessagePromptTemplate,
)
from langchain_ollama import ChatOllama
import streamlit as st

# Load environment variables from the expected directory
load_dotenv("./../.env")

# Streamlit Page Setup
st.set_page_config(page_title="GitHub RAG Assistant", layout="centered")
st.title("📄 GitHub PDF Q&A with Ollama")

# Repository Configurations targeting your specific repository link
REPO_URL = "https://github.com"
COMMIT_SHA = "65dd176885ca8995d9a8e2f8a5d458a3ad3b1a3c"
LOCAL_REPO_DIR = "ollama_train_repo"
DATASET_SUBDIR = os.path.join(LOCAL_REPO_DIR, "rag-dataset")


# Cached helper to pull data only once
@st.cache_resource
def load_github_dataset(repo_url, commit_sha, local_dir, sub_dir):
  # 1. Clone the main repository if it doesn't exist
  if not os.path.exists(local_dir):
    with st.spinner("Cloning repository from GitHub..."):
      repo = Repo.clone_from(repo_url, local_dir)
      # Checkout the specific snapshot/commit hash from your URL
      repo.git.checkout(commit_sha)

  # 2. Gather all PDF files recursively from inside 'rag-dataset'
  pdfs = []
  if os.path.exists(sub_dir):
    for root, dirs, files in os.walk(sub_dir):
      for file in files:
        if file.endswith(".pdf"):
          pdfs.append(os.path.join(root, file))

  # 3. Parse gathered PDFs into Langchain documents
  docs = []
  for pdf in pdfs:
    loader = PyMuPDFLoader(pdf)
    temp = loader.load()
    docs.extend(temp)
  return docs


def format_docs(docs):
  return "\n\n".join([x.page_content for x in docs])


# Automatically process dataset on start
with st.spinner("Fetching and processing PDF dataset from GitHub..."):
  try:
    docs = load_github_dataset(REPO_URL, COMMIT_SHA, LOCAL_REPO_DIR, DATASET_SUBDIR)
    context = format_docs(docs)
    st.success(f"Successfully processed {len(docs)} pages from GitHub!")
  except Exception as e:
    st.error(f"Error downloading or processing dataset: {e}")
    st.stop()

# Interactive User interface
question = st.text_input("Ask a question about your documents:", "How to maintain car?")
words = st.slider("Max words in response:", min_value=10, max_value=200, value=50)

if st.button("Generate Answer"):
  if not context.strip():
    st.warning("The 'rag-dataset' folder inside the cloned repo is empty or contains no PDFs.")
  else:
    with st.spinner("Ollama is thinking..."):
      # Configurations for local LLM
      base_url = "http://localhost:11434"
      model = "llama3.2:latest"
      llm = ChatOllama(base_url=base_url, model=model)

      # System and Human message setups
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

      # Execution chain
      qna_chain = template | llm | StrOutputParser()
      response = qna_chain.invoke(
          {"context": context, "question": question, "words": words}
      )

      st.markdown("### Answer")
      st.write(response)
