
from opensearchpy import OpenSearch

from services.embedding_service import EmbeddingService


class RetrievalService:
    """Retrieve relevant policy documents using vector search."""

    def __init__(self):
        self.client = OpenSearch(
            hosts=[{"host": "localhost", "port": 9200}],
            use_ssl=False,
            verify_certs=False,
        )

        self.embedding_service = EmbeddingService()
        self.index_name = "acme-policies-vectors"

    def semantic_search(self, question: str, top_k: int = 3):
        query_vector = self.embedding_service.embed_text(question)

        search_query = {
            "size": top_k,
            "query": {
                "knn": {
                    "embedding": {
                        "vector": query_vector,
                        "k": top_k,
                    }
                }
            },
            "_source": [
                "policy_id",
                "title",
                "department",
                "content",
            ],
        }

        response = self.client.search(
            index=self.index_name,
            body=search_query,
        )

        return [
            {
                "policy_id": hit["_source"]["policy_id"],
                "title": hit["_source"]["title"],
                "department": hit["_source"]["department"],
                "content": hit["_source"]["content"],
                "score": hit["_score"],
            }
            for hit in response["hits"]["hits"]
        ]

    def keyword_search(self, question: str, top_k: int = 3):
        """Retrieve policy documents using BM25 keyword search."""

        search_query = {
            "size": top_k,
            "query": {
                "match": {
                    "content": {
                        "query": question
                    }
                }
            },
            "_source": [
                "policy_id",
                "title",
                "department",
                "content",
            ],
        }

        response = self.client.search(
            index=self.index_name,
            body=search_query,
        )

        return [
            {
                "policy_id": hit["_source"]["policy_id"],
                "title": hit["_source"]["title"],
                "department": hit["_source"]["department"],
                "content": hit["_source"]["content"],
                "score": hit["_score"],
            }
            for hit in response["hits"]["hits"]
        ]

    def hybrid_search(self, question: str, top_k: int = 3):
        """Combine semantic and BM25 results using RRF."""

        rrf_constant = 60

        semantic_results = self.semantic_search(question, top_k)
        keyword_results = self.keyword_search(question, top_k)

        combined = {}

        # Add semantic search rankings
        for rank, result in enumerate(semantic_results, start=1):
            policy_id = result["policy_id"]

            combined[policy_id] = {
                **result,
                "rrf_score": 1 / (rrf_constant + rank),
                "semantic_rank": rank,
                "keyword_rank": None,
            }

        # Add BM25 rankings
        for rank, result in enumerate(keyword_results, start=1):
            policy_id = result["policy_id"]

            if policy_id in combined:
                combined[policy_id]["rrf_score"] += (
                    1 / (rrf_constant + rank)
                )
                combined[policy_id]["keyword_rank"] = rank
            else:
                combined[policy_id] = {
                    **result,
                    "rrf_score": 1 / (rrf_constant + rank),
                    "semantic_rank": None,
                    "keyword_rank": rank,
                }

        ranked_results = sorted(
            combined.values(),
            key=lambda item: item["rrf_score"],
            reverse=True,
        )

        return ranked_results[:top_k]
