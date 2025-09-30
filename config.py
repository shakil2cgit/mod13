# File: /research-assistant-ai/research-assistant-ai/config.py

import os

class Config:
    OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
    GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
    
    # API endpoints
    OPENAI_API_ENDPOINT = "https://api.openai.com/v1"
    
    # Memory settings
    SHORT_TERM_MEMORY_LIMIT = 100  # Number of items to keep in short-term memory

    # Other constants
    DEFAULT_LANGUAGE = "en"
    MAX_QUERY_LENGTH = 2048  # Maximum length for user queries
    
    # Summarization settings
    SUMMARIZATION_MODEL_NAME = "gemini-pro"
    SUMMARIZATION_PROMPT = "Provide a concise summary of the following document. Focus on the main objectives, methods, and key findings. The summary should be easy to understand for someone who has not read the full document:\n\n---\n\n{document_text}"
    SUMMARIZATION_MAX_INPUT_LENGTH = 100000 # Limit input text length for summarization to manage token limits

    @staticmethod
    def validate():
        if not Config.GEMINI_API_KEY:
            raise ValueError("Gemini API key is not set.")