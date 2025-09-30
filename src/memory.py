# src/memory.py

from collections import deque
from typing import List
from langchain_community.vectorstores import Chroma
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain.schema import Document
from config import Config

class MemoryManager:
    """
    Manages both short-term (session) and long-term (persistent) memory for the agent.
    """
    def __init__(self, collection_name="research_assistant_ltm"):
        """
        Initializes the MemoryManager.
        - Short-term memory is a deque.
        - Long-term memory is a Chroma vector store.
        """
        # 1. Short-Term Memory (for current session)
        self.short_term_memory = deque(maxlen=Config.SHORT_TERM_MEMORY_LIMIT)

        # 2. Long-Term Memory (across sessions)
        # Initialize embeddings model
        self.embeddings = GoogleGenerativeAIEmbeddings(model="models/embedding-001", google_api_key=Config.GEMINI_API_KEY)
        
        # Initialize ChromaDB for persistent storage
        # It will create the directory if it doesn't exist
        self.vector_store = Chroma(
            collection_name=collection_name,
            embedding_function=self.embeddings, # type: ignore
            persist_directory="./chroma_db" 
        )
        self.retriever = self.vector_store.as_retriever()

    def add_to_short_term_memory(self, user_query: str, agent_response: str):
        """Adds a user query and agent response to the short-term memory."""
        self.short_term_memory.append((user_query, agent_response))

    def get_short_term_memory_str(self) -> str:
        """Returns the short-term memory as a formatted string."""
        if not self.short_term_memory:
            return "No conversation history yet."
        
        history = "\n".join([f"User: {q}\nAgent: {a}" for q, a in self.short_term_memory])
        return f"Current Conversation History:\n{history}"

    def add_documents_to_memory(self, documents: List[Document]):
        """
        Adds document chunks to the vector store.
        
        Args:
            documents (List[Document]): A list of LangChain Document objects.
        """
        if not documents:
            return
        ids = self.vector_store.add_documents(documents)
        # Persist the changes to disk
        self.vector_store.persist()
        print(f"Added {len(documents)} document chunks to the vector store. IDs: {ids}")

    def search_memory(self, query: str, k: int = 5) -> List[Document]:
        """Searches the vector store for documents similar to the query."""
        print(f"Searching vector store for: '{query}'")
        return self.retriever.get_relevant_documents(query, k=k)