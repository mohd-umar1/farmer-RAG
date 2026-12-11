import logging
import os
import re
import subprocess
import sys
from pathlib import Path

from dotenv import load_dotenv

# Load .env before the heavy imports
BASE_DIR = Path(__file__).resolve().parent
for env_file in (BASE_DIR / ".env", BASE_DIR.parent / ".env"):
    if env_file.exists():
        load_dotenv(env_file, override=True, encoding="utf-8-sig")
        break
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
# After the embedding model is downloaded once, this skips slow Hugging Face checks:
# os.environ["HF_HUB_OFFLINE"] = "1"

import streamlit as st

# Lets "python main.py" work: relaunch through Streamlit with the theme applied
if __name__ == "__main__" and not st.runtime.exists():
    sys.exit(subprocess.call([
        sys.executable, "-m", "streamlit", "run", __file__,
        "--theme.base=light",
        "--theme.primaryColor=#1F5C3A",
        "--theme.secondaryBackgroundColor=#EEF3EE",
        "--theme.textColor=#1B241E",
        "--client.toolbarMode=minimal",
    ]))

import chromadb

from langchain_groq import ChatGroq
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"  # must match ingestion
LLM_MODEL = "openai/gpt-oss-20b"
TOP_K = 4
HISTORY_TURNS = 6
# Chunks scoring below this similarity (0 to 1) are treated as not relevant.
MIN_SIMILARITY = 0.30

DB_CANDIDATES = [BASE_DIR / "chroma_db", BASE_DIR.parent / "chroma_db"]
DB_PATH = next((p for p in DB_CANDIDATES if p.exists()), DB_CANDIDATES[0])

LANGUAGES = ["English", "Hindi", "Urdu", "Marathi", "Gujarati", "Tamil", "Telugu", "Kannada", "Punjabi"]
STATES = [
    "Maharashtra", "Gujarat", "Madhya Pradesh", "Uttar Pradesh", "Rajasthan",
    "Karnataka", "Tamil Nadu", "Andhra Pradesh", "Telangana", "Punjab", "Haryana", "Other",
]
EXAMPLES = [
    "My tomato leaves have brown spots. What could it be?",
    "Why are my cotton leaves turning yellow?",
    "How can I improve my soil before sowing?",
]
DATA_CANDIDATES = [BASE_DIR / "Data", BASE_DIR.parent / "Data"]
DATA_PATH = next((p for p in DATA_CANDIDATES if p.exists()), DATA_CANDIDATES[0])
HELPLINE = "Kisan Call Centre: 1800-180-1551 (free)"

# Plain greetings / thanks: no need to search the knowledge base
SMALL_TALK = re.compile(
    r"^\s*(h+i+|h+e+l+o+|h+e+y+|namaste|namaskar|thanks?|thank you|ok(ay)?|bye|"
    r"good (morning|afternoon|evening))[\s!.?]*$",
    re.IGNORECASE,
)

SYSTEM_PROMPT = """You are AgriWise, a farm advice service. Write the way an experienced,
honest agriculture extension officer talks to a farmer.

How to write:
- Answer in {language}, in everyday words.
- Start with the answer itself. No praise for the question, no introduction,
  no closing summary, no emojis.
- Be brief: usually under 180 words. Use short paragraphs, and a short list only
  for steps or several possible causes. No large headings or tables.
- If the crop, growth stage or symptom is unclear and it changes the advice,
  ask one specific question.

How to stay trustworthy:
- Use the passages below as your source and mark facts taken from them as [1], [2].
- Never invent doses, quantities, statistics, scheme details or sources.
- Say plainly when you are not sure. For a disease, a description alone cannot
  confirm it, so say what to check in the field.
- For chemicals, tell the farmer to follow the product label and local advice.
- If there are no passages, say this is not covered in your documents, give only
  safe general guidance, and suggest the local Krishi Vigyan Kendra.
- If the farmer only greets or thanks you, reply in one or two friendly sentences.

Farmer's location: {city}, {state}

Passages:
{context}
"""

STYLE = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Noto+Sans:wght@400;600;700&family=Noto+Nastaliq+Urdu&display=swap');
html, body, [data-testid="stAppViewContainer"] p, li, h1, h2, h3, textarea, button p {
    font-family: 'Noto Sans', 'Noto Nastaliq Urdu', sans-serif;
}
[data-testid="stChatMessage"] p, [data-testid="stChatMessage"] li { line-height: 1.7; unicode-bidi: plaintext; }
h1 { color: #1F5C3A; border-bottom: 3px solid #C99A2E; padding-bottom: .4rem; }
</style>
"""

st.set_page_config(page_title="AgriWise", page_icon="🌱", layout="centered")
st.markdown(STYLE, unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Build the database from PDFs (only when it is empty)
# ---------------------------------------------------------------------------
def ingest(database):
    from langchain_community.document_loaders import DirectoryLoader, PyPDFLoader
    from langchain_text_splitters import RecursiveCharacterTextSplitter

    documents = []
    if DATA_PATH.exists():
        documents = DirectoryLoader(str(DATA_PATH), glob="*.pdf", loader_cls=PyPDFLoader).load()

    for doc in documents:
        doc.metadata["district"] = Path(doc.metadata.get("source", "")).stem

    splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=80)
    chunks = splitter.split_documents(documents)
    if not chunks:
        raise RuntimeError(f"No readable PDF text found in {DATA_PATH}")

    for start in range(0, len(chunks), 1000):
        database.add_documents(chunks[start:start + 1000])


# ---------------------------------------------------------------------------
# Load everything once
# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner=False)
def load_resources():
    if not os.getenv("GROQ_API_KEY"):
        raise ValueError("GROQ_API_KEY is missing. Add it to your .env file.")

    embeddings = HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL,
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
    )

    client = chromadb.PersistentClient(path=str(DB_PATH))
    names = [c if isinstance(c, str) else c.name for c in client.list_collections()]
    name = "langchain" if "langchain" in names or not names else names[0]

    database = Chroma(client=client, collection_name=name, embedding_function=embeddings)
    if database._collection.count() == 0:
        ingest(database)
    space = (database._collection.metadata or {}).get("hnsw:space", "l2")

    llm = ChatGroq(model=LLM_MODEL, temperature=0.2)
    prompt = ChatPromptTemplate.from_messages([
        ("system", SYSTEM_PROMPT),
        MessagesPlaceholder("history"),
        ("human", "{input}"),
    ])
    translator = ChatPromptTemplate.from_messages([
        ("system", "Rewrite the farmer's message as a short English search query. Reply with the query only."),
        ("human", "{input}"),
    ]) | llm | StrOutputParser()

    database.similarity_search("warm up", k=1)

    return {"database": database, "space": space, "translator": translator,
            "chain": prompt | llm | StrOutputParser()}


# ---------------------------------------------------------------------------
# RAG helpers
# ---------------------------------------------------------------------------
def search(query):
    """Return only chunks that are actually relevant to the query."""
    res = load_resources()
    relevant = []
    for doc, distance in res["database"].similarity_search_with_score(query, k=TOP_K):
        # embeddings are normalized, so distance converts straight to cosine similarity
        similarity = 1 - distance / 2 if res["space"] == "l2" else 1 - distance
        if similarity >= MIN_SIMILARITY:
            relevant.append(doc)
    return relevant


def retrieve(question, language, history):
    if SMALL_TALK.match(question):
        return []

    # The embedding model only understands English well
    query = question
    if language != "English" or not question.isascii():
        query = load_resources()["translator"].invoke({"input": question}).strip() or question

    docs = search(query)

    # Short follow-ups need the previous question for meaning
    if not docs and history and len(question.split()) < 6:
        previous = next((m["content"] for m in reversed(history) if m["role"] == "user"), "")
        if previous:
            docs = search(f"{previous} {query}")
    return docs


def docs_to_sources(docs):
    sources = []
    for d in docs:
        meta = d.metadata or {}
        path = str(meta.get("source") or meta.get("file_name") or meta.get("filename") or "Document")
        page = meta.get("page")
        sources.append({
            "name": Path(path.replace("\\", "/")).stem.replace("_", " "),
            "page": page + 1 if isinstance(page, int) else page,  # PDF loaders count from 0
            "text": d.page_content,
        })
    return sources


def answer_stream(question, language, city, state, history, sources_out):
    docs = retrieve(question, language, history)
    sources_out.extend(docs_to_sources(docs))
    context = "\n\n".join(f"[{i}] {d.page_content}" for i, d in enumerate(docs, 1))

    yield from load_resources()["chain"].stream({
        "input": question,
        "language": language,
        "city": city or "city not given",
        "state": state,
        "context": context or "No passages found.",
        "history": [(m["role"], m["content"]) for m in history[-HISTORY_TURNS:]],
    })


def show_sources(sources, question):
    """Be open about what each answer rests on."""
    if sources:
        with st.expander(f"Where this comes from ({len(sources)})"):
            for number, s in enumerate(sources, 1):
                page = f", page {s['page']}" if s["page"] is not None else ""
                st.markdown(f"**[{number}] {s['name']}**{page}")
                st.caption(s["text"][:500] + ("…" if len(s["text"]) > 500 else ""))
    elif not SMALL_TALK.match(question):
        st.caption(f"No matching document was found, so please confirm this advice. {HELPLINE}")


# ---------------------------------------------------------------------------
# Startup and sidebar
# ---------------------------------------------------------------------------
st.session_state.setdefault("messages", [])

try:
    with st.spinner("Opening the document library…"):
        load_resources()
except Exception:
    logging.exception("Startup failed")
    st.error("AgriWise could not start. Check the Data folder and API key; details are in the terminal.")
    st.stop()

with st.sidebar:
    st.subheader("About your farm")
    language = st.selectbox("Language", LANGUAGES)
    state = st.selectbox("State", STATES)
    city = st.text_input("City or district")

    if st.button("Start a new chat", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

    st.divider()
    st.markdown(f"**Need to speak to a person?**\n\n{HELPLINE}")


# ---------------------------------------------------------------------------
# Main page
# ---------------------------------------------------------------------------
AVATARS = {"user": ":material/person:", "assistant": ":material/eco:"}

st.title("AgriWise")
st.write(
    "Ask about your crop, soil or water. Answers show the documents they came from. "
    "Check with a local expert before spraying or spending money."
)

selected = None
examples_area = st.empty()
if not st.session_state.messages:
    with examples_area.container():
        st.write("You can ask things like:")
        for i, text in enumerate(EXAMPLES):
            if st.button(text, key=f"example_{i}", use_container_width=True):
                selected = text

last_question = ""
for message in st.session_state.messages:
    with st.chat_message(message["role"], avatar=AVATARS[message["role"]]):
        st.markdown(message["content"])
        if message["role"] == "user":
            last_question = message["content"]
        else:
            show_sources(message["sources"], last_question)

question = st.chat_input("Type your question: crop, problem, since when") or selected

if question:
    examples_area.empty()
    history = list(st.session_state.messages)

    with st.chat_message("user", avatar=AVATARS["user"]):
        st.markdown(question)

    with st.chat_message("assistant", avatar=AVATARS["assistant"]):
        sources = []
        try:
            answer = st.write_stream(
                answer_stream(question, language, city, state, history, sources)
            )
            if not str(answer).strip():
                raise ValueError("Empty answer from the model")

            show_sources(sources, question)
            # Save only complete exchanges, so errors never enter the chat history
            st.session_state.messages += [
                {"role": "user", "content": question},
                {"role": "assistant", "content": answer, "sources": sources},
            ]
        except Exception:
            logging.exception("Answer failed")
            st.error(f"The answer could not be prepared. Please ask again. {HELPLINE}")