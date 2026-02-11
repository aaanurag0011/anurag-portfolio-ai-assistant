# Portfolio Chatbot API

A simple RAG-based chatbot API that answers questions about your portfolio using your own text files.

## Folder Structure

```
python-chatbot-api/
├── main.py              # FastAPI application
├── rag.py               # RAG implementation (FAISS + OpenAI)
├── requirements.txt     # Python dependencies
├── .env.example         # Environment variables template
├── .env                 # Your actual API key (create this)
├── documents/           # Your text files go here
│   ├── resume.txt
│   └── projects.txt
└── README.md
```

## Setup Instructions

### 1. Install Python 3.10+
Make sure you have Python 3.10 or higher installed.

### 2. Create Virtual Environment
```bash
cd python-chatbot-api
python -m venv venv

# Windows
venv\Scripts\activate

# Mac/Linux
source venv/bin/activate
```

### 3. Install Dependencies
```bash
pip install -r requirements.txt
```

### 4. Configure Environment
```bash
# Copy the example env file
cp .env.example .env

# Edit .env and add your OpenAI API key
# OPENAI_API_KEY=sk-your-actual-key
```

### 5. Add Your Documents
Replace the sample content in the `documents/` folder with your actual:
- Resume
- Project descriptions
- Experience details
- Any other text files you want the chatbot to use

### 6. Run the API
```bash
uvicorn main:app --reload --host 0.0.0.0 --port 8000
```

The API will be available at `http://localhost:8000`

## API Endpoints

### POST /chat
Ask a question about the portfolio.

**Request:**
```json
{
  "question": "What programming languages do you know?"
}
```

**Response:**
```json
{
  "answer": "Based on my resume, I know Python, JavaScript, and their related frameworks..."
}
```

### GET /health
Health check endpoint.

## Testing with Postman

1. Open Postman
2. Create a new POST request to `http://localhost:8000/chat`
3. Set Headers: `Content-Type: application/json`
4. Set Body (raw JSON):
```json
{
  "question": "What is your work experience?"
}
```
5. Send the request

## Testing with cURL

```bash
curl -X POST "http://localhost:8000/chat" \
  -H "Content-Type: application/json" \
  -d '{"question": "What projects have you worked on?"}'
```

## How It Works

1. **Document Loading**: Text files from `documents/` folder are loaded and split into chunks
2. **Embedding**: Each chunk is converted to a vector embedding using OpenAI's embedding model
3. **Indexing**: Embeddings are stored in a FAISS vector database
4. **Query**: When you ask a question:
   - The question is converted to an embedding
   - FAISS finds the most similar document chunks
   - The relevant chunks are passed to GPT as context
   - GPT generates an answer using ONLY the provided context
5. **Anti-Hallucination**: The system prompt strictly instructs the LLM to only use provided context

## Notes

- The chatbot will only answer using information from your text files
- If information isn't found, it responds: "I don't have that information."
- Keep your `.env` file secret and never commit it to git
