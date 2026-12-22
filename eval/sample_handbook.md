# DocMind Handbook

## Chunking
Documents are split with a recursive character splitter. The default chunk size is 800
characters with an overlap of 120 characters.

## Storage
Embeddings are produced by a sentence-transformers model and stored in Chroma, a persistent
vector database that lives in the data directory.

## Authentication
When an API key is configured, every client must send it in the X-API-Key header. Requests
without a valid key receive HTTP 401.

## Answering policy
The assistant answers only from retrieved context and cites sources like [1]. When the answer is
not in the documents it replies: "I don't know based on the provided documents."
