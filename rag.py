"""
RAG (Retrieval-Augmented Generation) implementation using FAISS and OpenAI.
"""
import os
from pathlib import Path
from dotenv import load_dotenv
from openai import OpenAI
import numpy as np
import faiss


load_dotenv()

import os
import numpy as np
import faiss
from pathlib import Path
from openai import OpenAI
from typing import List, Dict, Optional


class RAGChatbot:
    """
    Production-ready RAG Chatbot with comprehensive retrieval.
    Guarantees complete answers for questions about projects, skills, and experience.
    """
    
    def __init__(self, docs_folder: str = "documents"):
        """
        Initialize the RAG chatbot.
        
        Args:
            docs_folder: Path to folder containing .txt documents
        """
        self.client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
        self.docs_folder = docs_folder
        self.chunks: List[str] = []
        self.chunk_metadata: List[Dict] = []
        self.index = None
        
        self._load_documents()
        self._build_index()
    
    def _load_documents(self):
        """Load and intelligently chunk all documents."""
        docs_path = Path(self.docs_folder)
        
        if not docs_path.exists():
            docs_path.mkdir(parents=True)
            print(f"Created '{self.docs_folder}' folder. Add your text files there.")
            return
        
        for file_path in docs_path.glob("*.txt"):
            with open(file_path, "r", encoding="utf-8") as f:
                content = f.read()
            
            # Smart chunking based on file type
            if "project" in file_path.name.lower():
                file_chunks = self._chunk_projects(content, str(file_path))
            else:
                file_chunks = self._chunk_general(content, str(file_path))
            
            self.chunks.extend([chunk["text"] for chunk in file_chunks])
            self.chunk_metadata.extend(file_chunks)
        
        print(f"✅ Loaded {len(self.chunks)} chunks from {docs_path}")
        project_count = sum(1 for m in self.chunk_metadata if m["type"] == "project")
        print(f"   📁 {project_count} project chunks")
        print(f"   📄 {len(self.chunks) - project_count} other chunks")
    
    def _chunk_projects(self, text: str, source: str) -> List[Dict]:
        """
        Smart chunking for project files.
        Keeps each project as a complete chunk.
        """
        chunks = []
        
        # Split by "---" or "PROJECT" markers
        if "---" in text:
            sections = text.split("---")
        else:
            import re
            sections = re.split(r'\n(?=PROJECT \d+:|Project:)', text, flags=re.IGNORECASE)
        
        for i, section in enumerate(sections):
            section = section.strip()
            if not section or len(section) < 50:
                continue
            
            chunks.append({
                "text": section,
                "source": source,
                "type": "project",
                "id": f"project_{i}",
                "file_name": Path(source).name
            })
        
        if not chunks:
            chunks.append({
                "text": text,
                "source": source,
                "type": "project",
                "id": "project_0",
                "file_name": Path(source).name
            })
        
        return chunks
    
    def _chunk_general(self, text: str, source: str, chunk_size: int = 600) -> List[Dict]:
        """Chunk general documents with context preservation."""
        chunks = []
        paragraphs = text.split("\n\n")
        current_chunk = ""
        chunk_id = 0
        
        for para in paragraphs:
            para = para.strip()
            if not para:
                continue
            
            if len(current_chunk) + len(para) < chunk_size:
                current_chunk += para + "\n\n"
            else:
                if current_chunk:
                    chunks.append({
                        "text": current_chunk.strip(),
                        "source": source,
                        "type": "general",
                        "id": f"general_{chunk_id}",
                        "file_name": Path(source).name
                    })
                    chunk_id += 1
                current_chunk = para + "\n\n"
        
        if current_chunk:
            chunks.append({
                "text": current_chunk.strip(),
                "source": source,
                "type": "general",
                "id": f"general_{chunk_id}",
                "file_name": Path(source).name
            })
        
        return chunks if chunks else [{
            "text": text,
            "source": source,
            "type": "general",
            "id": "general_0",
            "file_name": Path(source).name
        }]
    
    def _get_embedding(self, text: str) -> List[float]:
        """Get embedding from OpenAI."""
        response = self.client.embeddings.create(
            model="text-embedding-3-small",
            input=text
        )
        return response.data[0].embedding
    
    def _build_index(self):
        """Build FAISS vector index."""
        if not self.chunks:
            print("⚠️  No documents to index.")
            return
        
        print("🔄 Building vector index...")
        embeddings = []
        for chunk in self.chunks:
            emb = self._get_embedding(chunk)
            embeddings.append(emb)
        
        embeddings_array = np.array(embeddings).astype('float32')
        dimension = len(embeddings[0])
        
        self.index = faiss.IndexFlatL2(dimension)
        self.index.add(embeddings_array)
        
        print(f"✅ Built FAISS index with {self.index.ntotal} vectors\n")
    
    def _retrieve(self, question: str) -> List[str]:
        """
        Comprehensive retrieval strategy.
        Returns ALL relevant chunks based on question type.
        """
        question_lower = question.lower()
        
        # Keywords indicating need for comprehensive answers
        comprehensive_keywords = {
            'projects': ['project', 'projects', 'built', 'created', 'worked on', 'developed'],
            'skills': ['skill', 'skills', 'technology', 'technologies', 'tech stack', 'tools'],
            'experience': ['experience', 'work', 'job', 'worked at', 'company', 'role'],
            'all': ['all', 'everything', 'complete', 'full', 'list', 'entire']
        }
        
        # Check if question needs comprehensive answer
        needs_all_projects = any(kw in question_lower for kw in comprehensive_keywords['projects'])
        needs_all_skills = any(kw in question_lower for kw in comprehensive_keywords['skills'])
        needs_comprehensive = any(kw in question_lower for kw in comprehensive_keywords['all'])
        
        retrieved_chunks = []
        
        # Strategy 1: Get ALL project chunks if asking about projects
        if needs_all_projects or needs_comprehensive:
            project_chunks = [
                self.chunks[i] for i, meta in enumerate(self.chunk_metadata)
                if meta["type"] == "project"
            ]
            retrieved_chunks.extend(project_chunks)
        
        # Strategy 2: Add vector search results for context
        if self.index and self.index.ntotal > 0:
            top_k = 10 if (needs_comprehensive or needs_all_projects or needs_all_skills) else 5
            
            question_embedding = np.array([self._get_embedding(question)]).astype('float32')
            distances, indices = self.index.search(question_embedding, min(top_k, len(self.chunks)))
            
            vector_chunks = [self.chunks[i] for i in indices[0] if i < len(self.chunks)]
            retrieved_chunks.extend(vector_chunks)
        
        # Deduplicate while preserving order
        seen = set()
        unique_chunks = []
        for chunk in retrieved_chunks:
            if chunk not in seen:
                seen.add(chunk)
                unique_chunks.append(chunk)
        
        return unique_chunks[:15]  # Limit to top 15
    
    def answer(self, question: str) -> str:
        """
        Generate comprehensive answer using RAG.
        
        Args:
            question: User's question
            
        Returns:
            Natural language answer based on retrieved documents
        """
        context_chunks = self._retrieve(question)
        
        if not context_chunks:
            return "I don't have that information in my knowledge base."
        
        context = "\n\n---\n\n".join(context_chunks)
        
        system_prompt = """You are an enthusiastic and knowledgeable assistant helping people learn about Anurag Bhardwaj's background, projects, skills, and experience.

YOUR ROLE:
- Use the REFERENCE INFORMATION below as your foundation
- Craft engaging, natural, and conversational responses
- Provide comprehensive answers with proper context
- Connect different pieces of information to tell a complete story
- Be warm, professional, and helpful

CRITICAL RULES FOR COMPLETENESS:
✅ When asked about PROJECTS - mention ALL projects found in the reference
✅ When asked about SKILLS - list ALL skills mentioned
✅ When asked about EXPERIENCE - cover ALL relevant experience details
✅ Organize information clearly with proper structure
✅ Add context and explanations to make information meaningful
✅ Use natural language, not just bullet points (unless specifically asked)

ACCURACY RULES:
❌ DO NOT invent or fabricate information not in the reference
❌ DO NOT guess or make assumptions
❌ If information is missing, acknowledge it clearly
✅ Synthesize and explain using your own words (don't just copy-paste)
✅ Connect related information to provide insights

REFERENCE INFORMATION:
{context}

Now answer the question in a comprehensive, engaging way."""

        try:
            response = self.client.chat.completions.create(
                model="gpt-4o-mini",
                messages=[
                    {"role": "system", "content": system_prompt.format(context=context)},
                    {"role": "user", "content": question}
                ],
                temperature=0.7,
                max_tokens=1500,
            )
            return response.choices[0].message.content
        
        except Exception as e:
            print(f"❌ Error: {e}")
            return "I apologize, but I'm having trouble processing your question right now. Please try again."
    
    def answer_with_history(self, question: str, conversation_history: List[Dict] = None) -> str:
        """
        Answer with conversation history for multi-turn conversations.
        
        Args:
            question: Current question
            conversation_history: List of previous messages [{"role": "user/assistant", "content": "..."}]
            
        Returns:
            Answer that considers conversation context
        """
        context_chunks = self._retrieve(question)
        
        if not context_chunks:
            return "I don't have that information in my knowledge base."
        
        context = "\n\n---\n\n".join(context_chunks)
        
        system_prompt = """You are an enthusiastic assistant helping people learn about Anurag Bhardwaj.

Use the REFERENCE INFORMATION below and maintain context from the conversation.

CRITICAL: When asked about projects, skills, or experience - mention ALL items in the reference.

REFERENCE INFORMATION:
{context}"""

        messages = [{"role": "system", "content": system_prompt.format(context=context)}]
        
        if conversation_history:
            messages.extend(conversation_history)
        
        messages.append({"role": "user", "content": question})
        
        try:
            response = self.client.chat.completions.create(
                model="gpt-4o-mini",
                messages=messages,
                temperature=0.7,
                max_tokens=1500
            )
            return response.choices[0].message.content
        except Exception as e:
            print(f"❌ Error: {e}")
            return "I apologize, but I'm having trouble processing your question right now."
    
    def debug(self, question: str) -> Dict:
        """
        Debug mode - shows retrieval details.
        
        Args:
            question: Question to debug
            
        Returns:
            Dictionary with retrieval details and answer
        """
        print(f"\n{'='*70}")
        print(f"🔍 DEBUG: '{question}'")
        print(f"{'='*70}\n")
        
        context_chunks = self._retrieve(question)
        
        print(f"📊 Retrieved {len(context_chunks)} chunks:\n")
        
        for i, chunk in enumerate(context_chunks, 1):
            chunk_meta = None
            for j, meta in enumerate(self.chunk_metadata):
                if self.chunks[j] == chunk:
                    chunk_meta = meta
                    break
            
            print(f"--- Chunk {i} ---")
            if chunk_meta:
                print(f"Type: {chunk_meta['type']}")
                print(f"File: {chunk_meta['file_name']}")
            print(f"Preview: {chunk[:150].replace(chr(10), ' ')}...")
            print()
        
        answer = self.answer(question)
        
        print(f"{'='*70}")
        print(f"📝 ANSWER:")
        print(f"{'='*70}\n{answer}\n")
        
        return {
            "question": question,
            "chunks_retrieved": len(context_chunks),
            "answer": answer
        }


# EXAMPLE USAGE
if __name__ == "__main__":
    # Initialize chatbot
    print("🚀 Initializing RAG Chatbot...\n")
    chatbot = RAGChatbot(docs_folder="documents")
    
    print("\n" + "="*70)
    print("💬 TESTING CHATBOT")
    print("="*70 + "\n")
    
    # Test questions
    test_questions = [
        "What are Anurag's projects?",
        "What skills does Anurag have?",
        "Tell me about Anurag's experience",
    ]
    
    for question in test_questions:
        print(f"❓ {question}")
        print("-" * 70)
        answer = chatbot.answer(question)
        print(answer)
        print("\n")
    
    # Debug mode example
    print("\n" + "="*70)
    print("🐛 DEBUG MODE")
    print("="*70)
    chatbot.debug("What projects has Anurag built?")
    
    # Multi-turn conversation example
    print("\n" + "="*70)
    print("💬 MULTI-TURN CONVERSATION")
    print("="*70 + "\n")
    
    history = []
    
    q1 = "What does Anurag do?"
    a1 = chatbot.answer_with_history(q1, history)
    print(f"User: {q1}")
    print(f"Bot: {a1}\n")
    history.extend([
        {"role": "user", "content": q1},
        {"role": "assistant", "content": a1}
    ])
    
    q2 = "What technologies does he use?"
    a2 = chatbot.answer_with_history(q2, history)
    print(f"User: {q2}")
    print(f"Bot: {a2}\n")
