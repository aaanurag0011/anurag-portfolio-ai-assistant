"""
Portfolio Chatbot API - FastAPI with RAG
"""
import os
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from rag import RAGChatbot

app = FastAPI(title="Portfolio Chatbot API")

# CORS middleware for testing
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Initialize RAG chatbot
chatbot = RAGChatbot()


class ChatRequest(BaseModel):
    question: str


class ChatResponse(BaseModel):
    answer: str


@app.post("/chat", response_model=ChatResponse)
async def chat(request: ChatRequest):
    """Answer questions using portfolio documents."""
    answer = chatbot.answer(request.question)
    print(chatbot.chunks)
    return ChatResponse(answer=answer)


@app.get("/health")
async def health():
    """Health check endpoint."""
    return {"status": "ok"}
