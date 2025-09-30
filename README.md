# Research Assistant AI Agent

## Overview
The Research Assistant AI Agent is designed to assist users in managing and processing research-related tasks. It leverages advanced AI capabilities through the integration of LangGraph, OpenAI API, and Gemini API. The agent is capable of handling user queries, managing memory, and processing PDF documents to extract relevant information.

## Architecture
The project is structured into several key components:

- **Agent**: The core functionality of the AI agent is implemented in the `src/agent/__init__.py` file. This includes the integration of the language model, memory management, and query processing.

- **Memory**: The memory management system is divided into short-term and long-term memory, implemented in `src/memory.py`. Short-term memory tracks the current session, while long-term memory stores insights across sessions.

- **Utilities**: Utility functions for PDF processing are located in `src/utils/pdf_processor.py`. These functions handle tasks such as text extraction, chunking, and embedding generation.

## Memory Design
The memory system is crucial for the agent's performance. It consists of:
- **Short-Term Memory**: Maintains context during a user session, allowing for coherent interactions.
- **Long-Term Memory**: Stores valuable insights and information across sessions, enabling the agent to provide more informed responses over time.

## Example Queries
Here are some example queries you can ask the Research Assistant AI Agent:
- "Can you summarize the key points from the uploaded PDF?"
- "What are the main findings from my previous research sessions?"
- "Please help me find relevant literature on machine learning."

## Expected Responses
The agent will provide responses based on the context of the query and the information stored in its memory. For example:
- "The key points from the PDF include..."
- "From your previous sessions, the main findings are..."
- "Here are some relevant papers on machine learning..."

## Setup Instructions
1. Clone the repository:
   ```
   git clone <repository-url>
   cd research-assistant-ai
   ```

2. Create a `.env` file in the root directory and add your API keys and configuration settings.

3. Install the required dependencies:
   ```
   pip install -r requirements.txt
   ```

4. Run the application:
   ```
   python src/main.py
   ```

## Contributing
Contributions are welcome! Please feel free to submit a pull request or open an issue for any enhancements or bug fixes.

## License
This project is licensed under the MIT License. See the LICENSE file for more details.