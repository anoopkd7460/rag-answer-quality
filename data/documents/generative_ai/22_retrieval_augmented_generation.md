# Retrieval Augmented Generation

## Introduction

Retrieval-Augmented Generation, commonly called RAG, combines information retrieval with language model generation to answer questions using external knowledge.

## Core Concepts

A typical RAG pipeline loads documents, splits text into chunks, generates embeddings, stores vectors, retrieves relevant chunks for a question and provides the retrieved context to an LLM.

## Practical Example

A document assistant can retrieve relevant passages from technical manuals and use Gemini to answer user questions based on those passages.

## Advantages

Provides access to external knowledge, improves source traceability and can reduce unsupported answers when retrieval and prompting are effective.

## Limitations

Poor retrieval, missing context, incorrect chunking and model hallucinations can still produce inaccurate answers.

## Important Terminology

Retriever, embedding, vector database, chunking, semantic search, context, faithfulness

