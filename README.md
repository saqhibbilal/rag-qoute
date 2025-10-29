# RAG Knowledge Base (AR/EN) — LangChain + Chroma + Mistral

A simple bilingual **Retrieval-Augmented Generation (RAG)** system built using **LangChain**, **Chroma**, and **Mistral AI**.  
It supports both **English and Arabic Q&A**, works in **real mode** (using an LLM) or **offline mock mode**,  
and provides a CLI, API, and minimal Web UI for interaction.

---

## Features

- **Document Ingestion → Chunking → Embedding → Retrieval**
- **English + Arabic Q&A with source citations**
- **FastAPI-based REST API + Web UI interface**
- **Vector store:** Chroma (local persistence)
- **LLM provider:** Mistral (preferred) or OpenAI (fallback)
- **Mock mode:** Works fully offline with realistic pre-set answers
- **Latency & cost report per query**

---

## System Overview

### Ingestion

All `.txt` documents are loaded from `/data/`.

### Chunking

Each document is split into 500-character chunks with 100-character overlap  
using `RecursiveCharacterTextSplitter`.

### Embedding

Each chunk is embedded using either:

- `OpenAIEmbeddings` (if API key present), or
- `FakeEmbeddings` (offline mock mode).

The resulting vectors are stored locally in `/embeddings` via **Chroma**.

### Retrieval

When a query is made, the system performs a **semantic similarity search**  
over the Chroma index to fetch the top 3 most relevant chunks.

### Generation

- If `MISTRAL_API_KEY` is set → answers are generated using **Mistral LLM**.
- If `OPENAI_API_KEY` is set → uses OpenAI GPT model.
- If no key → responds via enhanced bilingual **mock logic**.

---

## Stack Used

| Component          | Tool                                   |
| ------------------ | -------------------------------------- |
| Language Framework | **LangChain**                          |
| Vector Database    | **Chroma**                             |
| Backend Framework  | **FastAPI**                            |
| Frontend           | **HTML + Vanilla JS (Jinja Template)** |
| LLM Provider       | **Mistral AI**                         |
| Optional           | **OpenAI API (fallback)**              |

---

## Setup Guide

### Clone the repo

```bash
git clone https://github.com/<your-username>/rag-knowledge-base.git
cd rag-knowledge-base

2️⃣ Create a virtual environment
python -m venv venv
.\venv\Scripts\activate

3️⃣ Install dependencies

pip install -r requirements.txt

4️⃣ Environment variables
You can use the provided .env file.
It already includes a temporary Mistral key (expires in 2 days).
You can also add your own later:
MISTRAL_API_KEY=your_mistral_key_here
OPENAI_API_KEY=your_openai_key_here
-------------------------------------------------------------------------------
Run Modes
🔹 Web UI

uvicorn api_app:app --reload

🔹 CLI Mode
python app.py

---------------------------------------------------------------------------------------
Example Questions

| English                                                | Arabic                                  |
| ------------------------------------------------------ | --------------------------------------- |
| What is the warranty for ALR-SL-90W?                   | ما هي مدة ضمان مصباح الشارع ALR-SL-90W؟ |
| Is ALR-PT-60W Tarsheed compliant?                      | هل مصباح ALR-PT-60W متوافق مع ترشيد؟    |
| What are the installation steps for streetlight poles? | ما خطوات تركيب أعمدة الإنارة؟           |
| Who founded Alrouf Lighting?                           | متى تأسست شركة الرؤوف للإضاءة؟          |


How It Works Internally

1. Load documents from /data
2. Split into chunks
3. Generate embeddings (OpenAI or mock)
4. Store in Chroma vector DB
5. On query → retrieve top matches
6. Feed context to Mistral/OpenAI
7. Generate bilingual answer with sources


```
