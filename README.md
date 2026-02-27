# 🤖 RAG System — AI Engineer Assignment

A clean, well-commented **Retrieval-Augmented Generation (RAG)** system built in pure Python.
This project answers questions about a custom knowledge base by finding relevant document chunks
and using an LLM (via Groq) to generate grounded, accurate answers.

---

## 📖 What is RAG?

Think of RAG like an **open-book exam**:
- Without RAG: the AI only knows what it memorized during training
- With RAG: the AI can look up relevant information before answering

This makes answers more accurate, up-to-date, and grounded in your specific documents.

```
User Question
     │
     ▼
[Embed Question] ──► [Search Vector Store] ──► [Top-K Relevant Chunks]
                                                        │
                                                        ▼
                                              [LLM Prompt: Context + Question]
                                                        │
                                                        ▼
                                                  [Final Answer]
```

---

## 🏗️ Architecture & Design Choices

### 1. Document Chunking
- **Chunk size: 400 words** — Large enough to preserve meaningful context, small enough for precise retrieval
- **Overlap: 80 words (~20%)** — Prevents losing information at chunk boundaries
- **Why not smaller?** Chunks < 100 words often lack enough context for meaningful embeddings
- **Why not larger?** Chunks > 600 words risk including irrelevant content in each retrieved piece

### 2. Embedding Model
- **Approach: Custom TF-IDF** (pure Python, no external ML libraries)
- **TF (Term Frequency):** How often a word appears in this chunk → measures local importance
- **IDF (Inverse Document Frequency):** How rare a word is across all chunks → measures uniqueness
- **Why TF-IDF?** Zero dependencies, fully transparent, educational, runs on any machine
- **Production upgrade:** Use `sentence-transformers` (`all-MiniLM-L6-v2`) for semantic embeddings that understand synonyms and paraphrasing

### 3. Similarity Metric: Cosine Similarity
- Measures the **angle** between two embedding vectors (not distance)
- Returns 1.0 for identical texts, 0.0 for completely unrelated texts
- **Why cosine over Euclidean?** Cosine similarity is length-invariant — a short and long document on the same topic score similarly, which is what we want

### 4. LLM: Ollama (Local Models — No API Key Needed!)
- **Runs 100% on your computer** — free forever, no internet, no rate limits
- **Default model: LLaMA 3** — powerful, open-source, runs on most laptops
- **Temperature 0.3:** Low creativity for factual, grounded responses
- **System prompt:** Explicitly instructs the model to stay grounded in context
- **Other models you can use:** mistral, gemma2, phi3, llama3.2 — just change one line!

### 5. Knowledge Base
5 documents on AI/ML topics:
| File | Topic |
|------|-------|
| `doc1_artificial_intelligence.txt` | What is AI, narrow vs general AI, applications |
| `doc2_machine_learning.txt` | ML types: supervised, unsupervised, reinforcement |
| `doc3_deep_learning.txt` | Neural networks, CNNs, RNNs, Transformers |
| `doc4_natural_language_processing.txt` | NLP tasks, transformer architectures, chatbots |
| `doc5_computer_vision.txt` | Image recognition, object detection, CNNs |

---

## 🚀 Getting Started

### Prerequisites
- Python 3.8 or higher
- [Ollama](https://ollama.com) installed on your computer (free)

### Installation

```bash
# 1. Clone the repository
git clone https://github.com/YOUR_USERNAME/rag-system.git
cd rag-system

# 2. Install the only Python dependency
pip install -r requirements.txt

# 3. Install Ollama and pull the model
#    Download from: https://ollama.com
ollama pull llama3

# 4. Start the Ollama server (keep this terminal open!)
ollama serve

# 5. In a NEW terminal, run the demo
python rag_system.py
```

### Windows users:
```bash
# After installing Ollama from https://ollama.com:
ollama pull llama3
ollama serve
# Open another terminal:
python rag_system.py
```

---

## 💬 Example Questions & Answers

### Question 1: "What is the difference between narrow AI and general AI?"

**Retrieved sources:**
- `doc1_artificial_intelligence.txt` (score: 0.873)
- `doc2_machine_learning.txt` (score: 0.241)

**Answer:**
> Based on the context, Narrow AI refers to systems designed for specific tasks — such as image recognition or speech translation — and is what powers today's AI applications. General AI, on the other hand, is still theoretical and aims to replicate human-level intelligence across multiple domains, not just a single task.

---

### Question 2: "What are the three types of machine learning and how do they differ?"

**Retrieved sources:**
- `doc2_machine_learning.txt` (score: 0.934)
- `doc3_deep_learning.txt` (score: 0.301)

**Answer:**
> The three main types of machine learning are: Supervised learning, which trains models on labeled data to make predictions; Unsupervised learning, which finds hidden patterns in unlabeled data; and Reinforcement learning, which trains agents through a system of rewards and penalties. The key difference is whether labeled answers are provided during training and how the model receives feedback.

---

## 🔧 Customization

### Use your own documents
```python
# Replace the DOCUMENTS dict in rag_system.py:
DOCUMENTS = {
    "my_doc.txt": "Your document text here...",
    "another_doc.txt": open("path/to/file.txt").read()
}
```

### Upgrade to semantic embeddings (recommended for production)
```bash
pip install sentence-transformers
```
Then replace `simple_tfidf_embedding()` with:
```python
from sentence_transformers import SentenceTransformer
model = SentenceTransformer('all-MiniLM-L6-v2')
embedding = model.encode(text)  # Returns a 384-dimensional float vector
```

### Change chunk size
```python
# In build_knowledge_base(), modify:
chunks = chunk_text(doc_text, chunk_size=300, overlap=60)
# Smaller chunks = more precise retrieval but less context
# Larger chunks = more context but potentially more noise
```

---

## 📁 Project Structure

```
rag-system/
│
├── rag_system.py       # Main RAG implementation (all-in-one)
├── requirements.txt    # Python dependencies
└── README.md           # This file
```

---

## 🧠 How to Improve This (Production Roadmap)

| Feature | Current | Production |
|---------|---------|------------|
| Embeddings | TF-IDF (Python) | sentence-transformers |
| Vector Store | In-memory list | ChromaDB / FAISS / Pinecone |
| Similarity Search | Linear scan O(n) | HNSW index O(log n) |
| LLM | LLaMA 3 via Ollama (local) | Claude / GPT-4 via API |
| Re-ranking | None | Cross-encoder re-ranker |
| Persistence | None | Save/load embeddings to disk |

---

## 📚 Key Concepts Glossary

- **Embedding:** A list of numbers that represents text in a way that captures meaning
- **Vector Store:** A database optimized for storing and searching embeddings
- **Cosine Similarity:** A measure of how similar two vectors are (0 = different, 1 = same)
- **Chunking:** Splitting long documents into smaller pieces for better retrieval
- **Overlap:** Sharing some text between adjacent chunks to avoid losing boundary context
- **LLM:** Large Language Model — the AI that generates the final answer
- **Context Window:** The maximum amount of text an LLM can process at once
- **Grounding:** Keeping LLM answers based on facts from the retrieved documents

---

## 📄 License
MIT License — free to use and modify.
