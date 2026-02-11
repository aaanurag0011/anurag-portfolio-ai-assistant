# Dockerfile for Portfolio Chatbot API (FastAPI + FAISS + OpenAI)

FROM python:3.11-slim

ENV PYTHONUNBUFFERED=1

RUN apt-get update \
	&& apt-get install -y --no-install-recommends \
	   build-essential \
	   cmake \
	   libopenblas-dev \
	   libomp-dev \
	   libgomp1 \
	   git \
	   curl \
	&& rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Install Python deps first (cache layer)
COPY requirements.txt ./
RUN pip install --upgrade pip setuptools wheel \
	&& pip install --no-cache-dir -r requirements.txt

# Copy application code
COPY . /app

# Create non-root user for safety
RUN useradd -m appuser && chown -R appuser /app
USER appuser

EXPOSE 8000

# Run Uvicorn server
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]

