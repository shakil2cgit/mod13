# File: /research-assistant-ai/research-assistant-ai/src/main.py

import os
import sys
from pathlib import Path

# Add project root to the Python path
sys.path.append(str(Path(__file__).parent.parent))

from config import Config
from agent import LangGraphAgent
from memory import MemoryManager
from utils.pdf_processor import process_pdf
import textwrap

def print_welcome_message():
    """Prints a welcome message and instructions for the user."""
    print("\n" + "="*50)
    print("🤖 Welcome to the Research Assistant AI Agent! 🤖")
    print("="*50)
    print("\nI am here to help you with your research by reading PDF documents.")
    print("You can interact with me using the following commands:")
    print("  - To upload and process a PDF: upload pdf: <path_to_your_pdf_file>")
    print("  - To ask a question about the uploaded documents: Just type your question!")
    print("  - To exit the application: type 'exit'")
    print("\nLet's get started!")
    print("-"*50)

def main():
    """Main function to run the CLI for the Research Assistant Agent."""
    try:
        Config.validate()
    except ValueError as e:
        print(f"Configuration error: {e}")
        return

    # Initialize memory manager
    memory_manager = MemoryManager()

    # Initialize the LangGraph agent
    agent = LangGraphAgent(memory_manager)

    print_welcome_message()
    
    while True:
        user_input = input("\n> ")

        if user_input.lower() == 'exit':
            print("Thank you for using the Research Assistant. Goodbye! 👋")
            break

        elif user_input.lower().startswith("upload pdf:"):
            try:
                # Extract path, removing potential quotes
                pdf_path_str = user_input.split("upload pdf:", 1)[1].strip()
                pdf_path = Path(pdf_path_str.strip('\'"'))

                if not pdf_path.exists():
                    print(f"❌ Error: PDF file not found at '{pdf_path}'")
                    continue
                
                print(f"Processing '{pdf_path.name}'... Please wait.")
                process_pdf(str(pdf_path), memory_manager)
                print(f"✅ Successfully processed and added '{pdf_path.name}' to memory.")

            except FileNotFoundError:
                print(f"❌ Error: The specified file was not found.")
            except Exception as e:
                print(f"❌ An unexpected error occurred while processing the PDF: {e}")
        else:
            print("🧠 Thinking...")
            response = agent.process_query(user_input)
            wrapped_response = textwrap.fill(response, width=100)
            print("\nAgent Response:\n" + "-"*15 + f"\n{wrapped_response}")

if __name__ == "__main__":
    main()