# RAG Answer Quality Lab

An end-to-end Retrieval-Augmented Generation (RAG) application that
retrieves relevant information from a curated AI/ML knowledge base and
generates context-grounded answers using Google's Gemini API.

------------------------------------------------------------------------

## 1. Project Overview

RAG Answer Quality Lab is an AI-powered question-answering application
built using Retrieval-Augmented Generation.

The project combines semantic document retrieval with Large Language
Model (LLM) generation to produce relevant, context-grounded answers.

Users can ask questions through an interactive Streamlit interface. The
system retrieves relevant information from its knowledge base, sends the
retrieved context to Gemini, and generates an answer with supporting
source references.

The project also includes an evaluation framework to measure retrieval
performance, faithfulness, and answer correctness.

### Project Objectives

-   Build an end-to-end RAG pipeline.
-   Create and manage a curated AI/ML knowledge base.
-   Implement semantic search using vector embeddings.
-   Generate context-grounded answers using Gemini.
-   Display retrieved source documents and similarity scores.
-   Evaluate retrieval and answer quality.
-   Provide an interactive user interface.

------------------------------------------------------------------------

## 2. Key Features

-   Document ingestion and text preprocessing.
-   Support for Markdown, TXT, and PDF documents.
-   Token-aware document chunking.
-   Configurable chunk size and overlap.
-   Semantic embeddings using Sentence Transformers.
-   Persistent vector storage using ChromaDB.
-   Semantic similarity-based document retrieval.
-   Configurable Top-K retrieval.
-   Gemini-powered answer generation.
-   Context-grounded response generation.
-   Source attribution and similarity scores.
-   Automated retrieval evaluation.
-   Faithfulness and answer correctness evaluation.
-   Interactive Streamlit chat interface.
-   Conversation history management.
-   Clear conversation functionality.
-   Automated unit and integration-flow tests.
-   JSON and CSV evaluation reports.

------------------------------------------------------------------------

## 3. Technology Stack

  Component              Technology
  ---------------------- -----------------------
  Programming Language   Python
  Document Processing    PyMuPDF
  Tokenization           tiktoken
  Embedding Framework    Sentence Transformers
  Embedding Model        all-MiniLM-L6-v2
  Vector Database        ChromaDB
  Large Language Model   Google Gemini API
  Backend Logic          Python
  Frontend               Streamlit
  Data Processing        NumPy, Pandas
  Visualization          Plotly
  Evaluation             Python, LLM Judge
  Testing                pytest
  Configuration          python-dotenv
  Version Control        Git and GitHub

------------------------------------------------------------------------

## 4. Knowledge Base

The project contains 22 curated Markdown documents covering AI and
machine learning fundamentals.

  Category                  Number of Documents
  ----------------------- ---------------------
  Machine Learning                            3
  Supervised Learning                         4
  Unsupervised Learning                       3
  Algorithms                                  3
  Deep Learning                               3
  Model Evaluation                            3
  Generative AI                               3
  **Total**                              **22**

### Topics Covered

-   Introduction to Machine Learning
-   Types of Machine Learning
-   Machine Learning Workflow
-   Supervised Learning
-   Linear Regression
-   Logistic Regression
-   Classification Algorithms
-   Unsupervised Learning
-   K-Means Clustering
-   Hierarchical Clustering
-   Decision Trees
-   Random Forest
-   Support Vector Machines
-   Artificial Neural Networks
-   Deep Learning Fundamentals
-   Convolutional Neural Networks
-   Model Evaluation Metrics
-   Overfitting and Underfitting
-   Cross-Validation
-   Natural Language Processing
-   Large Language Models
-   Retrieval-Augmented Generation

------------------------------------------------------------------------

## 5. System Architecture

The application follows a modular Retrieval-Augmented Generation
architecture.

``` text
                  AI/ML KNOWLEDGE BASE
                       22 Documents
                            |
                            v
                    Document Ingestion
                            |
                            v
                  Text Cleaning & Chunking
                            |
                            v
                  Sentence Transformers
                    Embedding Model
                            |
                            v
                       ChromaDB
                     Vector Store
                            |
                            |
USER QUESTION               |
      |                     |
      v                     |
Query Embedding             |
      |                     |
      v                     |
Semantic Retrieval <--------+
      |
      v
Top-K Relevant Chunks
      |
      v
Retrieved Context
      |
      v
Context + User Question
      |
      v
Google Gemini API
      |
      v
Grounded Answer Generation
      |
      v
Source Attribution
      |
      v
Streamlit Chat Interface
      |
      v
User Receives Answer
```

### Architecture Components

**1. Document Ingestion**

Loads documents from the knowledge base, extracts text, and prepares
document metadata.

**2. Text Chunking**

Splits document content into smaller token-aware chunks with
configurable overlap.

**3. Embedding Generation**

Converts document chunks into numerical vector representations using
Sentence Transformers.

**4. Vector Storage**

Stores document chunks, metadata, and embeddings in a persistent
ChromaDB collection.

**5. Semantic Retrieval**

Converts the user's question into an embedding and retrieves the most
relevant document chunks.

**6. Answer Generation**

Passes the question and retrieved context to Gemini to generate a
grounded answer.

**7. Source Attribution**

Displays relevant source filenames and retrieval similarity information.

**8. Streamlit Interface**

Provides an interactive interface for asking questions, viewing answers,
inspecting sources, and managing conversation history.

------------------------------------------------------------------------

## 6. Project Structure

``` text
rag-answer-quality-lab/
|
|-- app.py
|-- README.md
|-- requirements.txt
|-- .env.example
|-- .gitignore
|
|-- data/
|   |-- documents/
|   |   |-- algorithms/
|   |   |-- deep_learning/
|   |   |-- evaluation/
|   |   |-- generative_ai/
|   |   |-- machine_learning/
|   |   |-- supervised_learning/
|   |   |-- unsupervised_learning/
|   |
|   |-- evaluation/
|   |   |-- benchmark.json
|   |
|   |-- processed/
|   |-- vector_db/
|
|-- reports/
|   |-- evaluation/
|
|-- scripts/
|   |-- build_vector_store.py
|   |-- benchmark_retrieval.py
|   |-- list_gemini_models.py
|   |-- run_evaluation.py
|   |-- test_gemini_integration.py
|   |-- test_gemini_models.py
|   |-- test_rag_pipeline.py
|   |-- test_retrieval.py
|   |-- verify_phase2.py
|
|-- src/
|   |-- ingestion/
|   |-- embeddings/
|   |-- retrieval/
|   |-- generation/
|   |-- evaluation/
|   |-- ui/
|
|-- tests/
|   |-- test_application_flow.py
|   |-- test_chunking.py
|   |-- test_evaluation.py
|   |-- test_gemini.py
|   |-- test_ingestion.py
|   |-- test_ui_helpers.py
|   |-- test_vector_store.py
```

------------------------------------------------------------------------

## 7. Installation and Setup

### Prerequisites

-   Python 3.12 or a compatible Python version.
-   pip package manager.
-   Git.
-   Google Gemini API key.

### Step 1: Clone the Repository

``` bash
git clone https://github.com/anoopkd7460/rag-answer-quality.git
cd rag-answer-quality
```

### Step 2: Create a Virtual Environment

``` bash
python -m venv venv
```

Activate the virtual environment on Windows PowerShell:

``` powershell
.\venv\Scripts\Activate.ps1
```

### Step 3: Install Dependencies

``` bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### Step 4: Configure Environment Variables

Create a `.env` file in the project root.

Add the following configuration:

``` env
GEMINI_API_KEY=YOUR_GEMINI_API_KEY
GEMINI_MODEL=gemini-3.5-flash-lite
```

Get your Gemini API key from Google AI Studio:

https://aistudio.google.com/apikey

**Security:** Never commit your actual `.env` file or API key to GitHub.

### Step 5: Build the Vector Database

Run:

``` bash
python -m src.ingestion.ingestion_pipeline
python scripts/build_vector_store.py
python -m streamlit run app.py
```

This process:

1.  Loads processed document chunks.
2.  Generates embeddings.
3.  Stores vectors and metadata in ChromaDB.
4.  Creates or updates the persistent vector collection.

### Step 6: Launch the Application

``` bash
python -m streamlit run app.py
```

Open the application:

http://localhost:8501

------------------------------------------------------------------------

## 8. RAG Pipeline Implementation

### Document Ingestion

The ingestion pipeline reads documents from the knowledge base and
extracts their content.

Supported document formats:

-   Markdown (`.md`)
-   PDF (`.pdf`)
-   Text (`.txt`)

### Chunking

Documents are divided into smaller chunks to improve retrieval
efficiency.

  Parameter               Value
  --------------- -------------
  Chunk Size         500 tokens
  Chunk Overlap      100 tokens
  Tokenizer         cl100k_base

Each chunk receives a unique identifier and metadata.

### Embedding Generation

The project uses:

`sentence-transformers/all-MiniLM-L6-v2`

The model generates 384-dimensional embeddings. Embeddings are
normalized before being stored and queried.

### Vector Database

ChromaDB is used as the persistent vector database.

-   Collection: `rag_document_chunks`
-   Distance metric: Cosine

### Semantic Retrieval

The retrieval engine:

1.  Accepts the user's question.
2.  Generates a query embedding.
3.  Searches the ChromaDB collection.
4.  Returns the most relevant chunks.
5.  Provides similarity information and metadata.

The Streamlit interface supports a configurable retrieval range from 1
to 20 chunks.

### Gemini Answer Generation

The Gemini model receives:

-   User question.
-   Retrieved document context.
-   Grounding and citation instructions.
-   Answer-formatting instructions.

The generated response is designed to use the retrieved context rather
than unsupported external information.

------------------------------------------------------------------------

## 9. Evaluation Framework

The evaluation framework measures retrieval quality and generated-answer
quality.

### A. Retrieval Evaluation

**Hit Rate@K**

Measures whether at least one relevant source appears within the top K
results.

**Precision@K**

Measures the proportion of relevant unique source documents among the
top K retrieval positions.

**Mean Reciprocal Rank (MRR)**

Measures how highly the first relevant source appears in the retrieval
results.

### B. Answer Quality Evaluation

**Faithfulness**

Evaluates whether the generated answer is supported by the retrieved
context.

**Answer Correctness**

Evaluates whether the answer correctly addresses the user's question.

The project uses an LLM-based evaluator to estimate these quality
scores. These automated scores are preliminary estimates and should not
be treated as independent human validation.

### Run Retrieval-Only Evaluation

``` bash
python scripts/run_evaluation.py --retrieval-only
```

### Run Full Evaluation

``` bash
python scripts/run_evaluation.py
```

### Evaluation Reports

Reports are saved in:

``` text
reports/evaluation/
```

Supported formats:

-   JSON
-   CSV

------------------------------------------------------------------------

## 10. Initial Benchmark Results

The initial manually curated retrieval benchmark contained 10 questions.

  Metric                   Result
  ---------------------- --------
  Hit Rate@1                  80%
  Hit Rate@5                 100%
  Mean Reciprocal Rank     0.9500

These results represent the initial development benchmark and do not
establish performance on all possible user questions.

The evaluation framework can be extended with additional benchmark
questions and human-reviewed reference answers.

------------------------------------------------------------------------

## 11. Testing

The project includes automated tests for:

-   Document loading.
-   Text cleaning.
-   Document chunking.
-   Chunk metadata.
-   Vector storage.
-   Semantic retrieval.
-   Gemini generation.
-   RAG service integration.
-   Evaluation metrics.
-   LLM quality evaluation.
-   UI presentation helpers.
-   Application flow and error handling.

### Run All Tests

``` bash
python -m pytest tests -v
```

### Run Tests with Summary

``` bash
python -m pytest tests -q
```

### Compile-Check the Project

``` bash
python -m compileall src tests scripts app.py
```

Latest recorded regression result:

**53 tests passed, with one dependency deprecation warning.**

------------------------------------------------------------------------

## 12. Streamlit Application

The application provides an interactive chat interface.

### Available Features

**Question and Answer Interface**

Users can submit questions related to the available AI/ML knowledge
base.

**Retrieved Sources**

Displays retrieved source documents and their similarity information.

**Top-K Configuration**

Users can adjust the number of retrieved chunks from the sidebar.

**Conversation History**

Previous questions and answers remain visible during the active session.

**Clear Conversation**

Users can clear the current chat history.

### Example Questions

-   What is machine learning?
-   Explain supervised and unsupervised learning.
-   What is the difference between classification and regression?
-   Explain the attention mechanism in transformer models.
-   What are precision, recall and F1-score?
-   What is overfitting?
-   Explain cross-validation.

------------------------------------------------------------------------

## 13. Error Handling

The application includes handling for common Gemini API failures.

  Error                    Handling
  ------------------------ --------------------------------------------------
  503 Unavailable          Displays a temporary service-unavailable message
  504 Deadline Exceeded    Displays a timeout message
  429 Resource Exhausted   Displays a quota or rate-limit message
  401/403                  Displays an authentication or permission message
  Empty response           Reports that Gemini returned an empty response

The RAG service also preserves retrieved source information when answer
generation fails.

------------------------------------------------------------------------

## 14. Limitations

-   The knowledge base currently focuses on AI and machine learning
    topics.
-   Retrieval quality depends on the content and coverage of the
    knowledge base.
-   LLM-generated answers may occasionally be incomplete or incorrectly
    formatted.
-   Automated LLM evaluation may contain evaluator bias.
-   The initial benchmark is relatively small.
-   The application currently uses a local persistent vector database.
-   Production authentication and multi-user management are not
    implemented.

------------------------------------------------------------------------

## 15. Future Improvements

Potential future enhancements include:

-   Expand the knowledge base with additional technical documents.
-   Add PDF and document upload functionality.
-   Implement hybrid retrieval using BM25 and semantic search.
-   Add reranking for improved retrieval relevance.
-   Improve citation precision and answer-format validation.
-   Add human-reviewed answer evaluation.
-   Use independent models for generation and evaluation.
-   Add user authentication and multi-user support.
-   Implement deployment and production monitoring.
-   Add retrieval and generation performance dashboards.

------------------------------------------------------------------------

## 16. Author

**Anoop Kumar Dwivedi**

Master of Computer Applications (MCA)\
Data Science and Informatics\
National Institute of Technology, Patna

GitHub: https://github.com/anoopkd7460

Project Repository: https://github.com/anoopkd7460/rag-answer-quality

------------------------------------------------------------------------

## 17. Project Summary

RAG Answer Quality Lab demonstrates the development of an end-to-end RAG
application, integrating document ingestion, text chunking, embedding
generation, semantic retrieval, Gemini-powered answer generation,
automated evaluation, and an interactive Streamlit interface.

The project explores how retrieval quality and context grounding can be
used to improve the reliability and transparency of AI-powered
question-answering systems.

------------------------------------------------------------------------

*RAG Answer Quality Lab \| Retrieval-Augmented Generation \| AI/ML \|
Gemini API*
