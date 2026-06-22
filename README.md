# PubMed Medical RAG System V2

Medical Retrieval-Augmented Generation (RAG) system for answering medical questions using live PubMed research articles, vector search, graph-based knowledge retrieval, and Gemini LLM.

## Features

* 🔍 Live PubMed Search via NCBI E-Utilities API
* 🤖 Gemini-powered Query Rewriting
* 🧠 Hybrid Retrieval

  * Dense Retrieval (MedCPT Embeddings)
  * BM25 Retrieval
  * Reciprocal Rank Fusion (RRF)
* 📚 ChromaDB Vector Storage
* 🕸️ Neo4j Knowledge Graph
* 🔄 Cross-Encoder Neural Re-ranking
* ⚡ FastAPI REST API

---

# Project Structure

```text
.
├── app.py
├── pubmed_fetcher.py
├── rag_system.py
├── requirements.txt
├── .env
└── medical_rag_storage/
```

---

# Environment Variables

Create a `.env` file in the project root.

```env
NEO4J_URI=bolt://localhost:7687
NEO4J_USER=neo4j
NEO4J_PASSWORD=your_password

GOOGLE_API_KEY=your_google_api_key
NCBI_API_KEY=your_ncbi_api_key
```

---

# Install Dependencies

Create a virtual environment:

```bash
python -m venv venv
```

Activate it:

Linux / macOS

```bash
source venv/bin/activate
```

Windows

```powershell
venv\Scripts\activate
```

Install requirements:

```bash
pip install -r requirements.txt
```

---

# Neo4j Setup with Docker

Pull Neo4j image:

```bash
docker pull neo4j:5
```

Run Neo4j container:

```bash
docker run -d \
  --name neo4j-medical-rag \
  -p 7474:7474 \
  -p 7687:7687 \
  -e NEO4J_AUTH=neo4j/your_password \
  -v neo4j_data:/data \
  neo4j:5
```

Verify container:

```bash
docker ps
```

Open Neo4j Browser:

```text
http://localhost:7474
```

Login with:

```text
Username: neo4j
Password: your_password
```

Update `.env`

```env
NEO4J_URI=bolt://localhost:7687
NEO4J_USER=neo4j
NEO4J_PASSWORD=your_password
```

---

# Running the API

Start FastAPI server:

```bash
python app.py
```

or

```bash
uvicorn app:app --host 0.0.0.0 --port 8000 --reload
```

API will be available at:

```text
http://localhost:8000
```

Swagger UI:

```text
http://localhost:8000/docs
```

---

# API Usage

## Ask Medical Question

### Endpoint

```http
POST /api/ask
```

### Request

```json
{
  "query": "What are the latest treatments for Alzheimer's disease?",
  "max_articles": 5
}
```

### Response

```json
{
  "status": "success",
  "optimized_keyword": "alzheimer disease treatment",
  "fetched_articles_count": 5,
  "answer": "..."
}
```

---

# Retrieval Pipeline

```text
User Question
      │
      ▼
Gemini Query Rewriter
      │
      ▼
PubMed Search
      │
      ▼
Article Ingestion
 ├── ChromaDB
 └── Neo4j Graph
      │
      ▼
Hybrid Retrieval
 ├── Vector Search
 ├── BM25
 └── Graph Context
      │
      ▼
Cross Encoder Re-ranking
      │
      ▼
Gemini Synthesis
      │
      ▼
Final Answer
```

---

# Data Storage

## ChromaDB

Stores:

* Parent Documents
* Child Chunks
* Embeddings

Default path:

```text
medical_rag_storage/chroma/
```

## Neo4j

Stores extracted medical relationships such as:

```text
(Drug)-[:TREATS]->(Disease)

(Gene)-[:ASSOCIATED_WITH]->(Disease)

(Protein)-[:INTERACTS_WITH]->(Protein)
```

---

# Example Neo4j Query

View stored relationships:

```cypher
MATCH (a)-[r]->(b)
RETURN a,r,b
LIMIT 50;
```

Count entities:

```cypher
MATCH (n)
RETURN count(n);
```

---

# Notes

* Google Gemini API key is required.
* NCBI API key is optional but recommended to increase request limits.
* First startup may take time because MedCPT models are downloaded from Hugging Face.
* ChromaDB data persists locally.
* Neo4j data persists in Docker volume `neo4j_data`.

---

# Tech Stack

* FastAPI
* Gemini 2.5 Flash
* PubMed / NCBI E-Utilities
* ChromaDB
* Neo4j
* MedCPT
* BM25
* PyTorch
* Transformers

```
```
