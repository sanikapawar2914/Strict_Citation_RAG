# Strict-Citation Knowledge Assistant

## Overview

A Retrieval-Augmented Generation (RAG) system that answers questions using supplied documents, provides inline source citations, and refuses questions when sufficient evidence is unavailable.

The application supports both a command-line interface and a browser-based interface built using Flask, HTML, CSS and JavaScript. Answer generation runs locally through Ollama without requiring an external LLM API key.

## Technology Stack

- Python 3.10+
- PyMuPDF and Docling — document extraction
- BAAI/bge-small-en-v1.5 — embeddings
- ChromaDB — persistent vector database
- Ollama with Llama 3 — local answer generation
Flask - Web application backend
Web interface - HTML, CSS, JavaScript

## Setup and Execution

Install Python and Ollama. Open PowerShell in the project directory.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
ollama pull llama3:latest
```

Ensure Ollama is running and place the source documents inside `documents/`.

Build the knowledge base:

```powershell
python ingest.py
python chunking.py
python vector_store.py
```

Start the application:

```powershell
python app.py
```

Run evaluation:

```powershell
python eval.py
```

## Design Decisions

PyMuPDF provides efficient PDF extraction, while Docling preserves the RBI handbook's complex table structure. Documents are divided into token-aware chunks with overlap and source metadata. Table chunks preserve row, column and value relationships.

BGE embeddings represent text as 384-dimensional vectors. ChromaDB retrieves the five most semantically relevant chunks using cosine similarity.

Llama 3 generates structured claims with evidence identifiers. Python validates these identifiers and constructs citations using stored metadata. Unsupported or invalid responses can trigger the predefined refusal message.

Local inference avoids dependency on external generation APIs.

## Evaluation Results

| Metric | Result |
|---|---:|
| Documents processed | 5 |
| Indexed chunks | 1,292 |
| Total questions | 12 |
| Passed | 10 |
| Failed | 2 |
| Overall pass rate | 83.33% |
| Answerable pass rate | 75% |
| Trap refusal rate | 100% |
| Execution errors | 0 |
| Average latency | 57.614 seconds |

## Processing Outputs

- [Extracted Documents](outputs/extracted_documents.json)
- [Generated Chunks](outputs/chunks.json)
- [Evaluation Results](outputs/evaluation_results.json)
- [Execution Screenshots](screenshots/)

Evaluation logs are stored in `outputs/evaluation_results.json`.
Also the direct screenshots are provided in the outputs/evaluation

## Limitations

1.The evaluation uses keyword and source matching; it does not guarantee semantic correctness.
2. CPU-based local inference is slow, and complex PDF layouts may introduce extraction errors.

