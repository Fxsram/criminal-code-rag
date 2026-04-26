import re

import chromadb
import pymorphy3
from chromadb.utils import embedding_functions
from openai import OpenAI
from pypdf import PdfReader
from rank_bm25 import BM25Okapi

from config import OPENROUTER_API_KEY, OPENROUTER_BASE_URL, MODEL_NAME

client = OpenAI(
    base_url=OPENROUTER_BASE_URL,
    api_key=OPENROUTER_API_KEY,
)

chroma_client = chromadb.PersistentClient(path="chroma_db")

embedding_func = embedding_functions.SentenceTransformerEmbeddingFunction(
    model_name="all-MiniLM-L6-v2"
)

collection = chroma_client.get_or_create_collection(
    name="documents",
    embedding_function=embedding_func
)

morph = pymorphy3.MorphAnalyzer()

all_chunks = []
bm25 = None

def rebuild_bm25():
    global bm25

    if not all_chunks:
        bm25 = None
        return

    tokenized_chunks = [tokenize(chunk) for chunk in all_chunks]
    bm25 = BM25Okapi(tokenized_chunks)


def load_chunks_from_chroma():
    global all_chunks

    data = collection.get()

    documents = data.get("documents", [])

    all_chunks = documents

    rebuild_bm25()

    print(f"Loaded {len(all_chunks)} chunks from Chroma into BM25")

def tokenize(text: str):
    words = re.findall(r"[а-яА-ЯёЁ]+", text.lower())
    return [morph.parse(w)[0].normal_form for w in words]

def extract_text_from_pdf(file_path: str) -> str:
    reader = PdfReader(file_path)
    text = ""

    for page in reader.pages:
        page_text = page.extract_text()
        if page_text:
            text += page_text + "\n"

    return text


def split_text(text: str, chunk_size: int = 1000, overlap: int = 200):
    chunks = []
    start = 0

    while start < len(text):
        end = start + chunk_size
        chunks.append(text[start:end])
        start += chunk_size - overlap

    return chunks

def split_law_by_articles(text: str):
    pattern = r'(?=\nСтатья\s+\d+[\.-]?\s+)'
    parts = re.split(pattern, text)

    chunks = []

    for part in parts:
        part = part.strip()

        if part.startswith("Статья") and len(part) > 300:
            chunks.append(part)

    return chunks

def add_pdf_to_knowledge_base(file_path: str):
    global bm25

    text = extract_text_from_pdf(file_path)
    chunks = split_law_by_articles(text)

    for chunk in chunks:
        all_chunks.append(chunk)

    tokenized_chunks = [tokenize(chunk) for chunk in all_chunks]

    bm25 = BM25Okapi(tokenized_chunks)

    for i, chunk in enumerate(chunks):
        collection.add(
            documents=[chunk],
            ids=[f"{file_path}_{i}"],
            metadatas=[{
                "source": file_path,
                "chunk": i
            }]
        )

    return len(chunks)

def bm25_search(question: str, top_k: int = 5):
    tokenized_query = tokenize(question)
    scores = bm25.get_scores(tokenized_query)

    ranked = sorted(
        zip(all_chunks, scores),
        key=lambda x: x[1],
        reverse=True
    )

    return [chunk for chunk, score in ranked[:top_k] if score > 0]

def ask_question(question: str) -> str:
    semantic_results = collection.query(
        query_texts=[question],
        n_results=5
    )

    semantic_chunks = semantic_results["documents"][0]
    bm25_chunks = bm25_search(question, top_k=15)

    context_chunks = list(dict.fromkeys(bm25_chunks + semantic_chunks))
    context = "\n\n".join(context_chunks)

    prompt = f"""
    Ты юридический помощник по законодательству Республики Казахстан.
    Отвечай только на основе контекста.

    Правила:
    1. Если в контексте есть подходящие статьи, дай ответ по ним.
    2. Не начинай с фразы "в предоставленном контексте нет прямого определения", если в контексте есть информация по вопросу.
    3. Указывай номера статей, если они есть.
    4. Не придумывай статьи и наказания вне контекста.

    Контекст:
    {context}

    Вопрос:
    {question}

    Ответ:
    """

    response = client.chat.completions.create(
        model=MODEL_NAME,
        messages=[
            {"role": "user", "content": prompt}
        ],
    )
    print("QUESTION:", question)
    print("RESULTS:", semantic_results)
    print("CONTEXT:", context)
    return response.choices[0].message.content