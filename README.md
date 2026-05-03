# Smart PDF Chatbot (RAG)

A GenAI project that allows users to upload PDFs and ask questions about them using Retrieval Augmented Generation.

## Features

- Upload and chat with PDFs
- Semantic search using embeddings
- Vector database using ChromaDB
- Local LLM inference with Ollama
- Source citations with page numbers
- Streamlit chat interface

## Tech Stack

Python  
Streamlit  
pdfplumber  
sentence-transformers  
ChromaDB  
Ollama  

## Architecture

PDF → Text Extraction → Chunking → Embeddings → Vector DB → Retrieval → LLM → Answer

## Run the Project

Install dependencies:

pip install -r requirements.txt

Run the app:

streamlit run app.py

## Example Questions

Give a summary of the document  
What is the assignment about?  
What information must be included in the ID card?

## Screenshot

![App Screenshot](assets/screenshot.png)