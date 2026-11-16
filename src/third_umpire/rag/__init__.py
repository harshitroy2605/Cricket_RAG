"""Retrieval-augmented generation components for the cricket rule book.

Each sub-package holds one kind of component behind a common interface, with
several interchangeable implementations that are compared in experiments:

    loading.py   PDF -> clean text (and Markdown)
    chunking/    six chunking strategies              (registry: CHUNKERS)
    embedding/   dense models (LangChain Embeddings) + sparse encoders (BM25, SPLADE)
    indexing/    Qdrant collections: named dense + sparse vectors, cached by config
    retrieval/   dense, sparse, hybrid (RRF/DBSF), weighted fusion (registry: RETRIEVERS)
    reranking/   none, MMR, cross-encoders             (registry: RERANKERS)
    evaluation/  golden set, relevance, IR metrics, statistics, experiment engine, MLflow
"""
