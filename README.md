# **RAG Document Assistant**

A simple Retrieval-Augmented Generation (RAG) project that allows users to ask questions about their documents and get AI-generated answers based on relevant document content. The project uses semantic search to retrieve relevant information from documents and Groq LLM to generate responses using the retrieved context.

#### 🔗 Live demo: https://my-rag-document-assistant.streamlit.app

---

## **✨ Features**

1. Supports multiple document formats: PDF, TXT, CSV, Excel, DOCX, and JSON.
2. Splits documents into smaller text chunks.
3. Generates embeddings using Sentence Transformers.
4. Stores and retrieves embeddings using FAISS.
5. Performs semantic similarity search to find relevant content.
6. Uses Groq LLM to generate responses based on retrieved information.

---

## **🛠️ Tech Stack**

- Programming Language: Python
- LLM Framework: LangChain
- Embeddings: Sentence Transformers (all-MiniLM-L6-v2)
- Vector Database: FAISS
- Large Language Model(LLM): Groq
- Document Processing: PyPDF, PyMuPDF, Pandas
- Text Splitting: Recursive Character Text Splitter

---

## **⚙️ Working**

- The project follows a simple RAG pipeline:

1. Document Loading: Documents are loaded from the data/ directory using LangChain document loaders.
2. Text Chunking: Documents are divided into smaller chunks using Recursive Character Text Splitter to make retrieval more effective.
3. Embedding Generation: Sentence Transformers converts each text chunk into numerical vector representations.
4. Vector Storage: The generated embeddings are stored in a FAISS index for efficient similarity search.
5. Semantic Search: When a user asks a question, the system generates its embedding and retrieves the most relevant document chunks.
6. Response Generation: The retrieved content is passed as context to the Groq LLM, which generates a response based on the available information.

---

### 👤 **Developed by: Krishna Thombare**
