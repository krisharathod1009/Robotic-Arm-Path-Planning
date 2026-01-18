import os
import json
import yaml
import pickle
import numpy as np
import faiss
from sentence_transformers import SentenceTransformer
from load_corpus import load_text_from_file

CORPUS_ROOT = "corpus"

def collect_corpus_files():
    indexed_files = []

    for root, _, files in os.walk(CORPUS_ROOT):
        for f in files:
            if f.endswith((".json", ".yaml", ".yml")):
                indexed_files.append(os.path.join(root, f))

    return indexed_files


def preprocess_document(path):
    raw_text = load_text_from_file(path)
    doc = {
        "id": path,
        "text": raw_text
    }
    return doc


def build_vector_index():
    files = collect_corpus_files()
    print(f"Found {len(files)} corpus files.")

    model = SentenceTransformer("all-MiniLM-L6-v2")

    docs = []
    vectors = []

    for f in files:
        doc = preprocess_document(f)
        embedding = model.encode(doc["text"])

        docs.append(doc)
        vectors.append(embedding)

    vectors = np.array(vectors).astype("float32")

    index = faiss.IndexFlatL2(vectors.shape[1])
    index.add(vectors)

    return index, docs


def save_index(index, docs):
    os.makedirs("retriever/vector_store", exist_ok=True)

    faiss.write_index(index, "retriever/vector_store/corpus.index")

    with open("retriever/vector_store/corpus_docs.pkl", "wb") as f:
        pickle.dump(docs, f)


if __name__ == "__main__":
    index, docs = build_vector_index()
    save_index(index, docs)
    print("Corpus index built and saved to retriever/vector_store/")
