import os
from dotenv import load_dotenv
from langchain_groq import ChatGroq

from src.vector_store import FaissVectorStore
from src.data_loader import load_all_documents

load_dotenv()

class RAGSearch:
    
    def __init__(self, persist_dir="faiss_store", embedding_model="all-MiniLM-L6-v2", llm_model="openai/gpt-oss-20b", data_dir="data", model=None):

        self.vectorstore = FaissVectorStore(persist_dir, embedding_model, model=model)

        # Check whether FAISS index already exists
        faiss_path = os.path.join(persist_dir, "faiss.index")
        meta_path = os.path.join(persist_dir, "metadata.pkl")

        if os.path.exists(faiss_path) and os.path.exists(meta_path):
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
        self.llm = ChatGroq(api_key=groq_api_key, model=llm_model)

        print(f"[INFO] Groq LLM initialized: {llm_model}")

    def rewrite_query(self, query: str, history: list) -> str:
        """Turn a follow-up question into a complete one using the recent chat."""
        # Last 2 questions and answers, trimmed to save tokens
        chat = "\n".join(f"{m['role']}: {m['content'][:500]}" for m in history[-4:])

        prompt = f"""
        Rewrite the latest question so it makes sense without the chat history.
        If it is already complete or starts a new topic, return it unchanged.
        Return only the question. Do not answer it.

        Chat history:
        {chat}

        Latest question: {query}
        """

        return self.llm.invoke(prompt).content.strip() or query

    def answer(self, query: str, top_k: int = 5, history: list = None):
        """Return the LLM answer together with the chunks it was based on."""
        # The first question has no history, so it needs no extra LLM call
        if history:
            query = self.rewrite_query(query, history)

        results = self.vectorstore.query(query, top_k=top_k)
        results = [r for r in results if r["metadata"]]
        context = "\n\n".join(r["metadata"].get("text", "") for r in results)

        if not context:
            return "No relevant documents found.", []

        prompt = f"""
        Answer the question using only the context below.
        If the context does not contain the answer, say that the documents do not cover it.

        Question: {query}

        Context:
        {context}

        Answer:
        """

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
