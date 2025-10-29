from fastapi import FastAPI, Request, Form
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel
from utils import answer_question, chunk_and_embed
import os

app = FastAPI(title="RAG Knowledge Base API", version="1.0")
templates = Jinja2Templates(directory="templates")

# Ensure embeddings exist
if not os.path.exists("embeddings"):
    print(" Creating knowledge base (no embeddings found)...")
    chunk_and_embed()

class QueryRequest(BaseModel):
    question: str

@app.get("/", response_class=HTMLResponse)
async def home(request: Request):
    return templates.TemplateResponse("index.html", {"request": request})

@app.post("/ask")
async def ask_question(req: QueryRequest):
    result = answer_question(req.question)
    return {
        "answer": result["answer"],
        "sources": result["sources"],
        "latency_sec": result["latency_sec"],
        "cost_estimate": result["cost_estimate"],
    }
