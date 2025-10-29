import os
import glob
import time
from dotenv import load_dotenv
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import OpenAIEmbeddings, FakeEmbeddings
from langchain_mistralai import ChatMistralAI

load_dotenv()

# Load API keys
OPENAI_KEY = os.getenv("OPENAI_API_KEY")
MISTRAL_KEY = os.getenv("MISTRAL_API_KEY")

# Select embedding model (still using OpenAI for now since Mistral has no public embedding API)
if OPENAI_KEY:
    print("Using OpenAI embeddings")
    embedding_model = OpenAIEmbeddings(openai_api_key=OPENAI_KEY)
else:
    print("Using mock embeddings (no OpenAI key detected)")
    embedding_model = FakeEmbeddings(size=1536)

# Decide which LLM to use
def get_llm():
    if MISTRAL_KEY:
        print("Using Mistral AI LLM")
        return ChatMistralAI(api_key=MISTRAL_KEY, model="mistral-small")
    elif OPENAI_KEY:
        from langchain_community.llms import OpenAI
        print("Using OpenAI LLM")
        return OpenAI(temperature=0)
    else:
        print("Using enhanced mock LLM (offline mode)")
        return None  # handled manually


# Base directories
DATA_DIR = "data"
DB_DIR = "embeddings"

def load_documents():
    """Load all .txt files from the data folder"""
    documents = []
    for file_path in glob.glob(os.path.join(DATA_DIR, "*.txt")):
        with open(file_path, "r", encoding="utf-8") as f:
            text = f.read()
            documents.append({"content": text, "source": os.path.basename(file_path)})
    print(f"Loaded {len(documents)} documents.")
    return documents

def chunk_and_embed():
    """Split documents into chunks, embed, and store in Chroma"""
    docs = load_documents()
    splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=100)
    texts = []
    metadatas = []

    for doc in docs:
        chunks = splitter.split_text(doc["content"])
        for chunk in chunks:
            texts.append(chunk)
            metadatas.append({"source": doc["source"]})

    print(f"🔹 Created {len(texts)} text chunks.")

    # Create Chroma index
    db = Chroma.from_texts(texts, embedding_model, metadatas=metadatas, persist_directory=DB_DIR)
    db.persist()
    print("Embeddings stored in /embeddings folder successfully.")
    return db


def load_vector_db():
    """Reload existing Chroma index"""
    db = Chroma(persist_directory=DB_DIR, embedding_function=embedding_model)
    return db

def answer_question(question: str):
    """Retrieve similar chunks and generate a response with citations"""
    start = time.time()
    db = Chroma(persist_directory="embeddings", embedding_function=embedding_model)
    results = db.similarity_search(question, k=3)
    sources = [r.metadata["source"] for r in results]
    context = "\n\n".join([r.page_content for r in results])

    llm = get_llm()
    response_text = ""

    if llm is None:
        # Smarter mock mode
        if "warranty" in question.lower() or "ضمان" in question:
            response_text = "The ALR-SL-90W streetlight carries a 3-year warranty. (Offline mode)"
        elif "installation" in question.lower() or "تركيب" in question:
            response_text = "Install by aligning bolts, mounting pole, connecting wiring, and verifying voltage. (Offline mode)"
        elif "tarsheed" in question.lower() or "ترشيد" in question:
            response_text = "Yes, ALR-PT-60W complies with Tarsheed standards. (Offline mode)"
        else:
            response_text = "Based on stored documents, relevant details can be found in the listed sources. (Offline mode)"
    else:
        prompt = (
            f"Answer the following question in the same language as the input. "
            f"Use only this context:\n\n{context}\n\nQuestion: {question}\nAnswer:"
        )
        try:
            response = llm.invoke(prompt)
            response_text = response.content if hasattr(response, "content") else str(response)
        except Exception as e:
            response_text = f"(LLM Error) {e}"

    latency = round(time.time() - start, 2)
    cost = "≈ $0.001" if llm else "$0.00"

    return {
        "answer": response_text,
        "sources": list(set(sources)),
        "latency_sec": latency,
        "cost_estimate": cost
    }
