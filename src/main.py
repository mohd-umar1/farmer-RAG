import os
import re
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
import chromadb

from langchain_groq import ChatGroq
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
<<<<<<< HEAD
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
=======
from langchain_classic.chains.retrieval import create_retrieval_chain
from langchain_classic.chains.combine_documents import create_stuff_documents_chain
from langchain_core.prompts import ChatPromptTemplate
import streamlit as st
from farmer_proj.api.geocoding import get_coordinates

load_dotenv()

groq_key = os.getenv("GROQ_API_KEY")

if not groq_key:
    raise ValueError("groq api  key not found")

print("loading pdfs")

loader = DirectoryLoader(
    "D:\\farmer_proj_RAG\\farmer-proj\\src\\farmer_proj\\Data",
    glob="*.pdf",
    loader_cls=PyPDFLoader 
)

documents = loader.load()

for doc in documents:
    source = doc.metadata.get("source","")
    filename = os.path.basename(source)
    district = os.path.splitext(filename)[0]
    doc.metadata["district"] = district
>>>>>>> 7b160a66c04c754c73c536ebfd1bdf07012ffc9f


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"  # must match ingestion
LLM_MODEL = "openai/gpt-oss-20b"
TOP_K = 4
HISTORY_TURNS = 6

<<<<<<< HEAD
# Chunks scoring below this similarity (0 to 1) are treated as not relevant.
# Raise it if unrelated references still show up, lower it if real questions
# get no references.
MIN_SIMILARITY = 0.30

DB_CANDIDATES = [BASE_DIR / "chroma_db", BASE_DIR.parent / "chroma_db"]
DB_PATH = next((p for p in DB_CANDIDATES if p.exists()), DB_CANDIDATES[0])

LANGUAGES = ["English", "Hindi","Urdu", "Marathi", "Gujarati", "Tamil", "Telugu", "Kannada", "Punjabi"]
STATES = [
    "Maharashtra", "Gujarat", "Madhya Pradesh", "Uttar Pradesh", "Rajasthan",
    "Karnataka", "Tamil Nadu", "Andhra Pradesh", "Telangana", "Punjab", "Haryana", "Other",
]
=======
splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=80
)

chunks = splitter.split_documents(documents)

print(f"{len(chunks)} number of chunks created")
>>>>>>> 7b160a66c04c754c73c536ebfd1bdf07012ffc9f

SUGGESTIONS = [
    "What are the common diseases affecting tomato crops?",
    "How can I improve soil fertility?",
    "What causes yellow leaves in cotton plants?",
    "How can I manage pests in my crops?",
]

# Plain greetings / thanks: no need to search the knowledge base
SMALL_TALK = re.compile(
    r"^\s*(h+i+|h+e+l+o+|h+e+y+|namaste|namaskar|thanks?|thank you|ok(ay)?|bye|"
    r"good (morning|afternoon|evening))[\s!.?]*$",
    re.IGNORECASE,
)

SYSTEM_PROMPT = """
You are AgriWise, an agricultural assistant designed to help farmers.

<<<<<<< HEAD
Answer questions using the provided agricultural knowledge base.
=======
if os.path.exists(persist_directory):
    print("loading existing vector database")

    db=Chroma(
            persist_directory=persist_directory,
            embedding_function=embedding
    )
else:
    print("creating vector database")

    db=Chroma.from_documents(
        chunks,
        embedding,
        persist_directory=persist_directory
    )

data = db.get(include=["metadatas"])

print("Number of documents:", len(data["metadatas"]))

for metadata in data["metadatas"][:10]:
    print(metadata)

lang = input("enter your prefered language: ")

state = input("enter your State: ")

city = input("enter your city: ")

coordinates = get_coordinates(state,city)

print(coordinates['lat'],coordinates['lon'])

retriever = db.as_retriever(search_kwargs={"k":8
                                           })

llm =ChatGroq(
    model="openai/gpt-oss-20b",
    temperature=0.4
)

prompt = ChatPromptTemplate.from_template(
f"""
You are an expert agricultural assistant.

Answer the user's question using the retrieved context as your primary source.

Answer in {lang} language
>>>>>>> 7b160a66c04c754c73c536ebfd1bdf07012ffc9f

Instructions:

1. Give practical, accurate and easy-to-understand advice.
2. Use the retrieved context as your primary source of information.
3. Do not invent facts, statistics, pesticide doses or fertilizer quantities.
4. If the context does not contain enough information, clearly say so.
5. Explain technical agricultural terms in simple language.
6. Consider the farmer's location when relevant.
7. If the question is about crop diseases, explain symptoms,
   possible causes and recommended management.
8. For chemical treatments, avoid giving unsupported application doses.
   Recommend following the product label and local agricultural guidance.
9. Structure longer answers with headings and bullet points.
10. Respond in the selected language.
11. If the farmer only greets you or says thanks, reply in one or two friendly
    sentences and invite a farming question. Do not talk about documents or
    earlier topics unless they ask.

Farmer's preferred language: {language}
Farmer's state: {state}
Farmer's city: {city}

Retrieved agricultural information:

{context}
"""

st.set_page_config(page_title="AgriWise", page_icon="🌱", layout="centered")


# ---------------------------------------------------------------------------
# Load everything once
# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner=False)
def load_resources():
    if not DB_PATH.exists():
        raise FileNotFoundError(f"ChromaDB folder not found: {DB_PATH}")

    if not os.getenv("GROQ_API_KEY"):
        raise ValueError("GROQ_API_KEY is missing. Add it to your .env file.")

    embeddings = HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL,
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
    )

    # Use the collection that actually exists in the DB
    client = chromadb.PersistentClient(path=str(DB_PATH))
    names = [c if isinstance(c, str) else c.name for c in client.list_collections()]
    if not names:
        raise RuntimeError(f"No collections found in {DB_PATH}. Re-run your ingestion script.")
    collection_name = "langchain" if "langchain" in names else names[0]

    database = Chroma(
        client=client,
        collection_name=collection_name,
        embedding_function=embeddings,
    )
    doc_count = database._collection.count()
    if doc_count == 0:
        raise RuntimeError(f"Collection '{collection_name}' is empty. Re-run your ingestion script.")

    # Chroma returns a distance. How to turn it into similarity depends on the metric.
    space = (database._collection.metadata or {}).get("hnsw:space", "l2")

    llm = ChatGroq(model=LLM_MODEL, temperature=0.4)

    prompt = ChatPromptTemplate.from_messages([
        ("system", SYSTEM_PROMPT),
        MessagesPlaceholder("history"),
        ("human", "{input}"),
    ])
    chain = prompt | llm | StrOutputParser()

    database.similarity_search("warm up", k=1)  # so the first real question is fast

    return {"database": database, "space": space, "chain": chain, "doc_count": doc_count}


# ---------------------------------------------------------------------------
# RAG helpers
# ---------------------------------------------------------------------------
def search(query):
    """Return only chunks that are actually relevant to the query."""
    res = load_resources()
    results = res["database"].similarity_search_with_score(query, k=TOP_K)

    relevant = []
    for doc, distance in results:
        # embeddings are normalized, so distance converts straight to cosine similarity
        if res["space"] == "l2":
            similarity = 1 - distance / 2
        else:  # cosine or ip
            similarity = 1 - distance

        if similarity >= MIN_SIMILARITY:
            doc.metadata = {**(doc.metadata or {}), "similarity": round(similarity, 2)}
            relevant.append(doc)
    return relevant


def retrieve(question, history):
    if SMALL_TALK.match(question):
        return []

    docs = search(question)

    # Short follow-up like "what about its treatment?" finds nothing on its own,
    # so retry together with the previous question.
    if not docs and history and len(question.split()) < 6:
        previous = next((m["content"] for m in reversed(history) if m["role"] == "user"), "")
        if previous:
            docs = search(f"{previous} {question}")

    return docs


def format_context(docs):
    return "\n\n".join(f"[Source {i}] {d.page_content}" for i, d in enumerate(docs, start=1))


def docs_to_sources(docs):
    sources = []
    for d in docs:
        meta = d.metadata or {}
        sources.append({
            "source": str(meta.get("source") or meta.get("file_name")
                          or meta.get("filename") or "Document"),
            "page": meta.get("page"),
            "similarity": meta.get("similarity"),
            "text": d.page_content[:500],
        })
    return sources


def answer_stream(question, language, city, state, history, sources_out):
    res = load_resources()

    docs = retrieve(question, history)
    sources_out.extend(docs_to_sources(docs))

    chat_history = [(m["role"], m["content"]) for m in history[-HISTORY_TURNS:]]

    yield from res["chain"].stream({
        "input": question,
        "language": language,
        "city": city or "Not specified",
        "state": state or "Not specified",
        "context": format_context(docs) if docs else "No relevant documents found.",
        "history": chat_history,
    })


def show_sources(sources):
    if not sources:
        return
    with st.expander("References"):
        seen = set()
        number = 0
        for s in sources:
            key = (s["source"], s["page"], s["text"][:80])
            if key in seen:
                continue
            seen.add(key)
            number += 1
            page = f", page {s['page']}" if s["page"] is not None else ""
            score = f" (match {s['similarity']})" if s.get("similarity") is not None else ""
            st.markdown(f"**{number}. {Path(s['source']).name}**{page}{score}")
            st.write(s["text"])


# ---------------------------------------------------------------------------
# Session state and startup
# ---------------------------------------------------------------------------
st.session_state.setdefault("messages", [])
st.session_state.setdefault("language", "English")
st.session_state.setdefault("city", "")
st.session_state.setdefault("state", "Maharashtra")

try:
    with st.spinner("Loading, this takes a moment the first time..."):
        resources = load_resources()
except Exception as e:
    st.error(f"Could not start AgriWise: {e}")
    st.stop()


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------
with st.sidebar:
    st.header("Your details")

    st.session_state.language = st.selectbox(
        "Language", LANGUAGES, index=LANGUAGES.index(st.session_state.language)
    )
    st.session_state.state = st.selectbox(
        "State", STATES,
        index=STATES.index(st.session_state.state) if st.session_state.state in STATES else 0,
    )
    st.session_state.city = st.text_input("City / District", value=st.session_state.city)

    st.divider()
    if st.button("Clear chat", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

    st.caption(f"Knowledge base: {resources['doc_count']:,} chunks")


# ---------------------------------------------------------------------------
# Main page
# ---------------------------------------------------------------------------
st.title("AgriWise")
st.caption("Ask about crops, diseases, soil, fertilizers and irrigation.")

selected_question = None
suggestion_area = st.empty()

if not st.session_state.messages:
    with suggestion_area.container():
        st.write("Try asking:")
        for i, text in enumerate(SUGGESTIONS):
            if st.button(text, key=f"suggestion_{i}", use_container_width=True):
                selected_question = text

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if message["role"] == "assistant":
            show_sources(message.get("sources"))

typed_question = st.chat_input("Ask a farming question")
question = typed_question or selected_question

if question:
    suggestion_area.empty()

    history_before = list(st.session_state.messages)
    st.session_state.messages.append({"role": "user", "content": question})

    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        sources = []
        try:
            answer = st.write_stream(
                answer_stream(
                    question,
                    st.session_state.language,
                    st.session_state.city,
                    st.session_state.state,
                    history_before,
                    sources,
                )
            )

            if not answer or not str(answer).strip():
                answer = "I couldn't generate an answer. Please try rephrasing your question."
                st.markdown(answer)

            show_sources(sources)
            st.session_state.messages.append(
                {"role": "assistant", "content": answer, "sources": sources}
            )

        except Exception as e:
            st.error(f"Something went wrong: {e}")
            st.session_state.messages.append(
                {"role": "assistant", "content": "Sorry, something went wrong. Please try again."}
            )