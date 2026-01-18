import faiss
import pickle
from sentence_transformers import SentenceTransformer

def query_corpus(query, k=3):
    model = SentenceTransformer("all-MiniLM-L6-v2")

    index = faiss.read_index("retriever/vector_store/corpus.index")
    with open("retriever/vector_store/corpus_docs.pkl", "rb") as f:
        docs = pickle.load(f)

    q_vec = model.encode(query).astype("float32")
    distances, indices = index.search(q_vec.reshape(1, -1), k)

    results = []
    for idx in indices[0]:
        results.append(docs[idx])
    return results


if __name__ == "__main__":
    res = query_corpus("What are the joint limits of the UR5?")
    for r in res:
        print("\n--- RESULT ---")
        print("File:", r["id"])
        print(r["text"])
