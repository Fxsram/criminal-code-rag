from contextlib import asynccontextmanager

from fastapi import FastAPI
import os
import shutil
from fastapi import FastAPI, UploadFile, File
from pydantic import BaseModel
from rag import add_pdf_to_knowledge_base, ask_question, load_chunks_from_chroma


@asynccontextmanager
async def lifespan(app: FastAPI):
    load_chunks_from_chroma()
    print("BM25 initialized")

    yield



app = FastAPI(lifespan=lifespan)


class QuestionRequest(BaseModel):
    question: str

@app.post("/upload")
async def upload_file(file: UploadFile = File(...)):
    os.makedirs("data", exist_ok=True)

    file_path = f"data/{file.filename}"

    with open(file_path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)

    chunks_count = add_pdf_to_knowledge_base(file_path)

    return {
        "message": "Файл успешно загружен и индексирован",
        "file": file.filename,
        "chunks": chunks_count
    }


@app.post("/ask")
async def ask(request: QuestionRequest):
    answer = ask_question(request.question)

    return {
        "question": request.question,
        "answer": answer
    }