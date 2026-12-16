"""RAG search, contexts, index and corpus administration.

The package ``__init__`` stays import-free on purpose: ``main`` imports the
submodules conditionally (``RAG_MODE=true``) so that agno/lancedb are never
loaded in proxy mode.
"""
