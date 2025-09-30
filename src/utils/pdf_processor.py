# src/utils/pdf_processor.py

from langchain_community.document_loaders import PyPDFLoader
from langchain_core.documents import Document
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_google_genai import ChatGoogleGenerativeAI

from config import Config
from ..memory import MemoryManager

def process_pdf(pdf_path: str, memory_manager: MemoryManager):
    """
    Processes a PDF file by extracting text, chunking it, and storing it in memory.

    Args:
        pdf_path (str): The path to the PDF file.
        memory_manager (MemoryManager): The memory manager instance to store the chunks.
    """
    print(f"Processing PDF: {pdf_path}")
    
    # 1. Extract text from PDF
    loader = PyPDFLoader(pdf_path)
    documents = loader.load()

    # 2. Chunk the text
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    chunks = text_splitter.split_documents(documents)
    
    # 3. Generate a summary of the entire document (Bonus Challenge)
    print("Generating summary for the document...")
    full_text = "\n".join([doc.page_content for doc in documents])
    
    # Truncate text to avoid exceeding model's token limit
    if len(full_text) > Config.SUMMARIZATION_MAX_INPUT_LENGTH:
        full_text = full_text[:Config.SUMMARIZATION_MAX_INPUT_LENGTH]
        print("Warning: Document is too long. Summarizing the beginning of the document.")

    try:
        summarization_llm = ChatGoogleGenerativeAI(model=Config.SUMMARIZATION_MODEL_NAME, google_api_key=Config.GEMINI_API_KEY)
        summary_prompt = Config.SUMMARIZATION_PROMPT.format(document_text=full_text)
        summary_response = summarization_llm.invoke(summary_prompt)
        summary_text = summary_response.content

        # Create a special Document for the summary
        summary_document = Document(
            page_content=f"Summary of the document '{pdf_path}':\n{summary_text}",
            metadata={"source": pdf_path, "type": "summary"}
        )
        
        # Add the summary document to the list of chunks
        chunks.append(summary_document)
        print("✅ Summary generated successfully.")
    except Exception as e:
        print(f"❌ Failed to generate summary: {e}")

    # 4. Store all chunks and the summary in long-term memory
    memory_manager.add_documents_to_memory(chunks)
    print(f"Extracted and stored {len(chunks)} documents (chunks + summary) from the PDF.")