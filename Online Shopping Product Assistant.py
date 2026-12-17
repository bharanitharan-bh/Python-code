from typing import List

import chromadb
import ollama
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

OLLAMA_MODEL = "llama3.2"  # any model you've pulled: `ollama pull llama3.2`

app = FastAPI(title="Online Shopping Product Assistant")

# ChromaDB: persisted locally; uses its default embedding model for semantic search
chroma_client = chromadb.PersistentClient(path="./chroma_db")
collection = chroma_client.get_or_create_collection(name="products")


# ---------- Pydantic models ----------
class Product(BaseModel):
    id: int
    name: str = Field(..., min_length=1)
    category: str
    price: float = Field(..., gt=0)
    description: str = Field(..., min_length=5)
    in_stock: bool = True


class AskRequest(BaseModel):
    question: str = Field(..., min_length=3)
    top_k: int = Field(3, ge=1, le=10)


class AskResponse(BaseModel):
    answer: str
    sources: List[Product]


# ---------- Endpoints ----------
@app.post("/products", status_code=201)
def add_product(product: Product):
    pid = str(product.id)
    if collection.get(ids=[pid])["ids"]:
        raise HTTPException(status_code=409, detail="Product ID already exists")

    # The text that gets embedded for semantic search
    document = f"{product.name}. Category: {product.category}. {product.description}"
    collection.add(
        ids=[pid],
        documents=[document],
        metadatas=[product.model_dump()],
    )
    return {"message": "Product added", "product": product}


@app.get("/products", response_model=List[Product])
def get_products():
    data = collection.get(include=["metadatas"])
    return [Product(**m) for m in data["metadatas"]]


@app.post("/ask-product", response_model=AskResponse)
def ask_product(req: AskRequest):
    total = collection.count()
    if total == 0:
        raise HTTPException(status_code=404, detail="No products available")

    # 1. Semantic search
    results = collection.query(
        query_texts=[req.question],
        n_results=min(req.top_k, total),
    )
    metadatas = results["metadatas"][0]
    sources = [Product(**m) for m in metadatas]

    # 2. Build context for the LLM
    context = "\n".join(
        f"- {p.name} (Category: {p.category}, Price: {p.price}, "
        f"{'In stock' if p.in_stock else 'Out of stock'}): {p.description}"
        for p in sources
    )
    messages = [
        {
            "role": "system",
            "content": (
                "You are a helpful online shopping assistant. Answer ONLY using "
                "the product information provided. If the answer isn't there, "
                "say you don't have that information."
            ),
        },
        {
            "role": "user",
            "content": f"Products:\n{context}\n\nQuestion: {req.question}",
        },
    ]

    # 3. Generate answer with Ollama
    try:
        response = ollama.chat(model=OLLAMA_MODEL, messages=messages)
    except Exception as e:
        raise HTTPException(status_code=503, detail=f"Ollama error: {e}")

    return AskResponse(answer=response["message"]["content"], sources=sources)