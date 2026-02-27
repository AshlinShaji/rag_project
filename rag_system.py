import os
import re
import math
import requests


# ---------------------------------------------------------------------------
# Step 1: Load documents from folder
# ---------------------------------------------------------------------------

def load_documents(folder_path="documents"):
    # Read all .txt files from the given folder
    # Each file becomes one document in our knowledge base

    docs = {}

    if not os.path.exists(folder_path):
        print(f"Error: Folder '{folder_path}' not found.")
        print(f"Please create a folder named '{folder_path}' and add your .txt files inside it.")
        exit(1)

    txt_files = [f for f in os.listdir(folder_path) if f.endswith(".txt")]

    if not txt_files:
        print(f"Error: No .txt files found in '{folder_path}' folder.")
        exit(1)

    for filename in sorted(txt_files):
        filepath = os.path.join(folder_path, filename)
        with open(filepath, "r", encoding="utf-8") as f:
            content = f.read().strip()
        # Use the filename (without .txt) as the document name
        doc_name = filename.replace(".txt", "")
        docs[doc_name] = content
        print(f"  Loaded: {filename}")

    return docs


# ---------------------------------------------------------------------------
# Step 2: Split documents into chunks
# ---------------------------------------------------------------------------

def split_into_chunks(text, chunk_size=400, overlap=80):
    # Split text into words, then group them into overlapping chunks.
    # Overlap ensures we don't lose context at chunk boundaries.
    words = text.split()
    chunks = []
    start = 0

    while start < len(words):
        chunk = " ".join(words[start : start + chunk_size])
        chunks.append(chunk.strip())
        start += chunk_size - overlap

    return chunks


# ---------------------------------------------------------------------------
# Step 3: Create TF-IDF embeddings
# ---------------------------------------------------------------------------

def get_tfidf(text):
    # Convert text into a dictionary of word scores using TF-IDF.
    # TF = how often a word appears here
    # IDF = how rare the word is across all chunks (applied later)

    common_words = {
        "the","a","an","and","or","but","in","on","at","to","for","of","with",
        "is","are","was","were","be","been","have","has","had","do","does","did",
        "this","that","it","its","we","they","as","by","from","into","not","also",
        "can","use","used","such","more","these","their","which","will","would"
    }

    words = re.findall(r'\b[a-z]{2,}\b', text.lower())
    words = [w for w in words if w not in common_words]

    if not words:
        return {}

    total = len(words)
    counts = {}
    for w in words:
        counts[w] = counts.get(w, 0) + 1

    tf = {w: c / total for w, c in counts.items()}
    return tf


def build_knowledge_base(folder_path="documents"):
    print(f"\nLoading documents from '{folder_path}' folder...\n")

    docs = load_documents(folder_path)
    all_chunks = []

    # Chunk every document
    for doc_name, text in docs.items():
        chunks = split_into_chunks(text)
        for i, chunk in enumerate(chunks):
            all_chunks.append({
                "text": chunk,
                "source": doc_name,
                "chunk_id": i
            })

    # Calculate how many chunks each word appears in (for IDF)
    doc_freq = {}
    chunk_tfs = []

    for chunk in all_chunks:
        tf = get_tfidf(chunk["text"])
        chunk_tfs.append(tf)
        for word in tf:
            doc_freq[word] = doc_freq.get(word, 0) + 1

    total_chunks = len(all_chunks)

    # Apply IDF weighting to get final TF-IDF scores
    for i, chunk in enumerate(all_chunks):
        tfidf = {}
        for word, tf_score in chunk_tfs[i].items():
            idf = math.log(total_chunks / doc_freq[word])
            tfidf[word] = tf_score * idf
        chunk["embedding"] = tfidf

    print(f"\nReady! Loaded {len(docs)} documents → {len(all_chunks)} chunks.\n")
    return all_chunks


# ---------------------------------------------------------------------------
# Step 4: Find the most relevant chunks for a question
# ---------------------------------------------------------------------------

def cosine_similarity(vec_a, vec_b):
    # Measure how similar two vectors are.
    # Returns a score between 0 (unrelated) and 1 (very similar).
    common = set(vec_a) & set(vec_b)
    if not common:
        return 0.0

    dot = sum(vec_a[w] * vec_b[w] for w in common)
    mag_a = math.sqrt(sum(v**2 for v in vec_a.values()))
    mag_b = math.sqrt(sum(v**2 for v in vec_b.values()))

    if mag_a == 0 or mag_b == 0:
        return 0.0

    return dot / (mag_a * mag_b)


def find_relevant_chunks(question, knowledge_base, top_k=3):
    question_vec = get_tfidf(question)

    scored = []
    for chunk in knowledge_base:
        score = cosine_similarity(question_vec, chunk["embedding"])
        scored.append((score, chunk))

    scored.sort(key=lambda x: x[0], reverse=True)
    return scored[:top_k]


# ---------------------------------------------------------------------------
# Step 5: Ask Ollama to generate an answer
# ---------------------------------------------------------------------------

def ask_ollama(question, relevant_chunks, model="llama3"):
    # Build context from the retrieved chunks
    context = ""
    for i, (score, chunk) in enumerate(relevant_chunks, 1):
        context += f"[Source {i}: {chunk['source']}]\n{chunk['text']}\n\n"

    system_prompt = (
        "You are a helpful assistant. Answer the user's question using only "
        "the provided context. If the context doesn't have enough information, "
        "say so honestly. Keep your answer clear and concise."
    )

    user_prompt = f"Context:\n{context}\nQuestion: {question}"

    try:
        response = requests.post(
            "http://localhost:11434/api/chat",
            json={
                "model": model,
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user",   "content": user_prompt}
                ],
                "stream": False,
                "options": {
                    "temperature": 0.3,
                    "num_predict": 600
                }
            },
            timeout=120
        )
        response.raise_for_status()
        return response.json()["message"]["content"]

    except requests.exceptions.ConnectionError:
        return (
            "Error: Could not connect to Ollama.\n"
            "Please make sure Ollama is running.\n"
            f"Also check that you have the model: ollama pull {model}"
        )


# ---------------------------------------------------------------------------
# Step 6: Full RAG pipeline
# ---------------------------------------------------------------------------

def answer_question(question, knowledge_base, model="llama3"):
    print(f"\n{'='*55}")
    print(f"Question: {question}")
    print(f"{'='*55}")

    top_chunks = find_relevant_chunks(question, knowledge_base, top_k=3)

    print("\nRetrieved sources:")
    for i, (score, chunk) in enumerate(top_chunks, 1):
        preview = chunk["text"][:100].replace("\n", " ")
        print(f"  {i}. {chunk['source']} (score: {score:.3f}) — {preview}...")

    print("\nGenerating answer...\n")
    answer = ask_ollama(question, top_chunks, model)
    print(f"Answer:\n{answer}")
    print()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    OLLAMA_MODEL  = "llama3"
    DOCUMENTS_DIR = "documents"   # folder where your .txt files are kept

    kb = build_knowledge_base(DOCUMENTS_DIR)

    print("=" * 55)
    print("  RAG Chatbot — Ask anything about your documents!")
    print("  Type 'exit' to quit.")
    print("=" * 55)

    while True:
        print()
        question = input("Your question: ").strip()

        if not question:
            continue

        if question.lower() in ["exit", "quit", "q"]:
            print("Goodbye!")
            break

        answer_question(question, kb, model=OLLAMA_MODEL)