# src/agent.py

from typing import List, TypedDict

from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.graph import END, StateGraph

from config import Config
from memory import MemoryManager


class AgentState(TypedDict):
    """
    Represents the state of our agent. It's a dictionary that tracks key values
    as they are passed between nodes in the graph.
    """
    query: str
    documents: List[Document]
    chat_history: str
    response: str


class LangGraphAgent:
    """
    The core Research Assistant agent powered by LangGraph.
    """
    def __init__(self, memory_manager: MemoryManager):
        self.memory_manager = memory_manager
        self.llm = ChatGoogleGenerativeAI(model="gemini-pro", google_api_key=Config.GEMINI_API_KEY)
        self.graph = self._build_graph()

    def _build_graph(self):
        """Builds the LangGraph agent."""
        workflow = StateGraph(AgentState)

        # Define the nodes
        workflow.add_node("retrieve_docs", self.retrieve_docs)
        workflow.add_node("generate_response", self.generate_response)

        # Set the entry point
        workflow.set_entry_point("retrieve_docs")

        # Add edges
        workflow.add_edge("retrieve_docs", "generate_response")
        workflow.add_edge("generate_response", END)

        # Compile the graph
        return workflow.compile()

    def retrieve_docs(self, state: AgentState) -> AgentState:
        """
        Node to retrieve documents from the vector store based on the user query.
        """
        print("---NODE: RETRIEVE DOCS---")
        query = state["query"]
        documents = self.memory_manager.search_memory(query)
        return {"documents": documents, "query": query, "chat_history": state["chat_history"]}

    def generate_response(self, state: AgentState) -> AgentState:
        """
        Node to generate a response using the LLM based on the retrieved documents and chat history.
        """
        print("---NODE: GENERATE RESPONSE---")
        query = state["query"]
        documents = state["documents"]
        chat_history = state["chat_history"]

        prompt_template = """You are a research assistant. Answer the user's query based on the
        following context from your knowledge base (documents) and the current conversation history.
        If the context doesn't contain the answer, state that clearly.

        Context:
        {context}

        Conversation History:
        {chat_history}

        Query: {query}
        """
        prompt = ChatPromptTemplate.from_template(prompt_template)
        
        chain = prompt | self.llm
        
        context_str = "\n\n".join([doc.page_content for doc in documents])
        response = chain.invoke({
            "context": context_str,
            "chat_history": chat_history,
            "query": query
        })
        
        return {"response": response.content}

    def process_query(self, query: str) -> str:
        """
        Processes a user query through the LangGraph agent.
        """
        chat_history = self.memory_manager.get_short_term_memory_str()
        
        # Invoke the graph
        inputs = {"query": query, "chat_history": chat_history}
        final_state = self.graph.invoke(inputs)
        
        response = final_state["response"]
        
        # Update short-term memory
        self.memory_manager.add_to_short_term_memory(query, response)
        
        return response