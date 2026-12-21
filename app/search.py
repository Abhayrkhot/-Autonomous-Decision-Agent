"""What `search_documents` runs: supplied documents, stored knowledge, then reranking.

Documents supplied with a request are matched lexically (they are few and arrive with
the request). The owner's stored knowledge goes through hybrid retrieval
(app/knowledge.py). When a cross-encoder reranker is configured it rescores the union,
so both sources share one relevance scale; otherwise their own scores are used.
"""

from app.embeddings import Reranker
from app.knowledge import KnowledgeStore
from app.models import Document, RetrievedDocument
from app.retrieval import retrieve
from app.telemetry import tracer


class Retriever:
    def __init__(
        self,
        knowledge: KnowledgeStore | None = None,
        reranker: Reranker | None = None,
        limit: int = 5,
        candidates: int = 20,
    ) -> None:
        if not 1 <= limit <= candidates:
            raise ValueError("Retrieval needs 1 <= limit <= candidates")
        self.knowledge, self.reranker = knowledge, reranker
        self.limit, self.candidates = limit, candidates

    async def search(
        self, owner_id: str, query: str, documents: list[Document]
    ) -> list[RetrievedDocument]:
        found = retrieve(query, documents, limit=self.candidates)
        if self.knowledge:
            found += await self.knowledge.search(owner_id, query, self.candidates)
        if self.reranker and found:
            with tracer.start_as_current_span("search.rerank"):
                scores = await self.reranker.rerank(
                    query, [item.excerpt for item in found]
                )
            found = [
                item.model_copy(update={"score": round(min(1.0, max(0.0, score)), 6)})
                for item, score in zip(found, scores, strict=True)
            ]
        return sorted(found, key=lambda item: (-item.score, item.document_id))[
            : self.limit
        ]
