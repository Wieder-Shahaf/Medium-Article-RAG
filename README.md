# Medium Article RAG

Ask for three articles about productivity and a retrieval system can easily return three chunks from the same article. This individual project searches roughly 7,600 English-language Medium articles and deduplicates results by article ID before passing the evidence to a language model.

[Retrieval implementation](rag/retrieval.py) · [Development report (PDF)](DEVELOPMENT_PROCESS.pdf)

## From question to answer

1. Remove list-request wording from the query and embed the topic.
2. Search Pinecone for the 50 nearest chunks, keep one chunk per article, and pass up to 10 distinct articles to the answer step.
3. Return the answer, retrieved context, and augmented prompt so the caller can inspect which passages supported the response.

The final setting uses 512-token chunks with 20% overlap. On a **1,000-article subset**, all **nine manually scored questions** met the assignment criteria. The questions covered fact lookup, article lists, summaries, and recommendations. [Evaluation script](scripts/eval.py) · [Configuration](rag/config.py)

## Try it

From the repository root in a Python 3.11 environment:

```bash
python -m pip install -r requirements.txt
python -m pytest tests/
```

The unit tests run without API calls. For actual retrieval, configure the credentials in `.env.example` and a populated Pinecone namespace. Start `uvicorn app:app --port 8000` and send a question:

```bash
curl -s http://localhost:8000/api/prompt \
  -H 'Content-Type: application/json' \
  -d '{"question":"List exactly 3 articles about productivity."}'
```

Check the titles in the returned context to see the deduplication. [Environment template](.env.example) · [Index ingestion](scripts/ingest.py)
