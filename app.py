from src.data_loader import load_all_documents
from src.vector_store import FaissVectorStore
from src.search import RAGSearch

# Example Usage
if __name__ == "__main__":
    docs = load_all_documents("data")
    store = FaissVectorStore("faiss_store")

    # store.build_from_documents(docs)
    store.load()

    # print(store.query("How does human body work?", top_k=3))

    rag_search = RAGSearch()
    query = "How does human body work?"
    summary = rag_search.search_and_summarize(query, top_k=3)
    print("Summary:", summary)