"""Retrieval-augmented generation components for the cricket rule book.

Each sub-package holds one kind of component behind a common interface, with
several interchangeable implementations that are compared in experiments:

    loading/     PDF -> clean text (and Markdown)
    chunking/    six chunking strategies (registry: CHUNKERS)
    embedding/   dense embedding models as LangChain `Embeddings`
    indexing/    Qdrant collections (dense or hybrid)
    evaluation/  golden questions, relevance matching, IR metrics, MLflow tracking
"""
