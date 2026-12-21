from src.search import RAGSearch

# Example Usage
if __name__ == "__main__":

    rag_search = RAGSearch()
    query = "How does human body work?"
    summary = rag_search.search_and_summarize(query, top_k=3)
    print("Summary:", summary)