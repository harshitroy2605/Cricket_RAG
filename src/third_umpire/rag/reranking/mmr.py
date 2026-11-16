"""Strategy: maximal marginal relevance (MMR), implemented here.

Picks results one at a time, each maximising
    lambda * similarity(question, doc) - (1 - lambda) * max similarity(doc, already picked)
so near-duplicates of an already chosen chunk are pushed down. Useful when the corpus
has repeated text (here: the Test and four-day Test documents share most clauses).
Trade-off: diversity can push a second relevant chunk below a less relevant one.
"""

import numpy as np

from third_umpire.rag.reranking.base import Reranker, register


def _unit(v) -> np.ndarray:
    v = np.asarray(v, dtype=float)
    return v / (np.linalg.norm(v) or 1.0)


@register
class MMRReranker(Reranker):
    strategy = "mmr"
    needs_vectors = True
    lambda_mult: float = 0.7

    def compress_documents(self, documents, query, callbacks=None):
        docs = list(documents)
        if not docs:
            return []
        q = _unit(self.embedder.embed_query(query))
        vecs = np.array([_unit(d.metadata["_dense"]) for d in docs])
        relevance = vecs @ q
        chosen: list[int] = []
        while len(chosen) < min(self.top_n, len(docs)):
            best, best_score = None, -np.inf
            for i in range(len(docs)):
                if i in chosen:
                    continue
                redundancy = max((float(vecs[i] @ vecs[j]) for j in chosen), default=0.0)
                score = self.lambda_mult * relevance[i] - (1 - self.lambda_mult) * redundancy
                if score > best_score:
                    best, best_score = i, score
            chosen.append(best)
        return [docs[i] for i in chosen]
