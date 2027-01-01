import os
from dotenv import load_dotenv
from langchain_groq import ChatGroq

from src.vector_store import FaissVectorStore
from src.data_loader import load_all_documents

load_dotenv()

# Connects FAISS Vector Store with LLM.
class RAGSearch:
    # Intialize Vector Store
    def __init__(self, persist_dir="faiss_store", embedding_model="all-MiniLM-L6-v2", llm_model="openai/gpt-oss-20b", data_dir="data", model=None, chunks=None):

        self.vectorstore = FaissVectorStore(persist_dir, embedding_model, model=model)

        # Check whether FAISS index already exists
        faiss_path = os.path.join(persist_dir, "faiss.index")
        meta_path = os.path.join(persist_dir, "metadata.pkl")

        if chunks:
            self.vectorstore.build_from_chunks(chunks)

        elif os.path.exists(faiss_path) and os.path.exists(meta_path):
            self.vectorstore.load()

        else:
            print("[INFO] FAISS index not found. Building vector store...")
            docs = load_all_documents(data_dir)

            if not docs:
                raise ValueError("No documents found in the data folder.")

            self.vectorstore.build_from_documents(docs)

        # Initialize Groq API key
        groq_api_key = os.getenv("GROQ_API_KEY")

        if not groq_api_key:
            raise ValueError(
                "GROQ_API_KEY not found. Please configure your .env file."
            )

        # Initialize Groq LLM
        self.llm = ChatGroq(
            api_key=groq_api_key, model=llm_model, max_tokens=1024, reasoning_effort="low"
        )

        print(f"[INFO] Groq LLM initialized: {llm_model}")

    # Retrieval Process and Answer Generation
    def answer(self, query: str, top_k: int = 5, history: list = None):
        """Return the LLM answer together with the chunks it was based on."""
        history = history or []

        # Search with the previous question too, so follow-ups like
        # "what are its advantages?" find the right chunks
        previous = [m["content"] for m in history if m["role"] == "user"]
        search_query = f"{previous[-1]} {query}" if previous else query

        # Last 3 exchanges, trimmed to save tokens
        chat = "\n".join(f"{m['role']}: {m['content'][:500]}" for m in history[-6:])

        results = self.vectorstore.query(search_query, top_k=top_k)
        results = [r for r in results if r["metadata"]]
        context = "\n\n".join(r["metadata"].get("text", "") for r in results)   # Context for LLM

        if not context:
            return "No relevant documents found.", []

        # Prompt for LLM
        prompt = f"""
        Answer the question using only the context below.
        Use the chat history only to understand what the question refers to.
        If the context does not contain the answer, say that the documents do not cover it.

        Chat history:
        {chat or "None"}

        Question: {query}

        Context:
        {context}

        Answer:
        """
        # Pass the Prompt to LLM
        response = self.llm.invoke(prompt)

        return response.content, results

    def search_and_summarize(self, query: str, top_k: int = 5) -> str:
        return self.answer(query, top_k=top_k)[0]

# Example usage
if __name__ == "__main__":

    rag_search = RAGSearch()
    query = "What is AI and how it has evolved?"
    summary = rag_search.search_and_summarize(query, top_k=3)
    print("Summary:", summary)