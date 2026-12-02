# Day 01: FAQ Assistant using RAG

A simple Retrieval-Augmented Generation (RAG) assistant for an online shopping platform.

## How it works
1. 12 FAQs (delivery, returns, refunds, payments, cancellations) are stored in a ChromaDB vector database.
2. A user question is embedded and the most similar FAQs are retrieved.
3. The retrieved text is passed as context to an LLM (Google Gemini, free tier) with a constrained prompt.
4. Questions not covered by the FAQs get a fallback response (distance threshold + prompt rule).

## Run
```bash
pip install -r requirements.txt
jupyter notebook assignment.ipynb
```
