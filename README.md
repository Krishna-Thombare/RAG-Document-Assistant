# **RAG Document Assistant**

A simple Retrieval-Augmented Generation (RAG) project that allows users to ask questions about their documents and get AI-generated answers based on relevant document content. The project uses semantic search to retrieve relevant information from documents and Groq LLM to generate responses using the retrieved context.

#### 🔗 Live demo: https://my-rag-document-assistant.streamlit.app

---

## **✨ Features**

1. Ask questions about the sample documents or upload your own (PDF, TXT, CSV, Excel, DOCX, JSON)
2. View the retrieved chunks behind each answer, with file name, page and similarity score
3. Follow-up questions that understand the recent conversation
4. Use it as a guest, or log in with Google to save your chats
5. Create, reopen, continue, rename and delete chats
6. Usage limits to stay within the Groq free tier

---

## **🛠️ Tech Stack**

- **Language:**	Python
- **Interface:**	Streamlit
- **LLM:**	Groq (openai/gpt-oss-20b)
- **Framework:**	LangChain
- **Embeddings:**	Sentence Transformers (all-MiniLM-L6-v2)
- **Vector Search:**	FAISS
- **Database:**	MySQL (local), TiDB Cloud (deployed)
- **Login:**	Google sign-in with st.login

---

## **⚙️ Working**

- The project follows a simple RAG pipeline:

1. **Load:** documents are read from data/ or from your upload.
2. **Chunk:** text is split into chunks of up to 1,000 characters, with 200 overlap.
3. **Embed:** each chunk is converted into a vector.
4. **Index:** vectors are stored in a FAISS index.
5. **Retrieve:** the chunks closest to your question are found. For follow-ups, the previous question is included in the search.
5. **Generate:** Groq answers using those chunks and the last 3 exchanges.

- For logged-in users, messages and the text of uploaded documents are saved in MySQL. When a chat is reopened, the FAISS index is rebuilt from the saved chunks.

---

### 👤 **Developed by: Krishna Thombare**
