
import json

from opensearchpy import OpenSearch

from services.embedding_service import EmbeddingService


# 1. Connect to local OpenSearch
client = OpenSearch(
    hosts=[{"host": "localhost", "port": 9200}],
    use_ssl=False,
    verify_certs=False,
)

# 2. Initialize embedding service
embedding_service = EmbeddingService()

# 3. Load policy documents
with open("data/policies.json", "r", encoding="utf-8") as file:
    policies = json.load(file)

print(f"Loaded {len(policies)} policies.")

# 4. Generate embeddings and index documents
for policy in policies:
    embedding = embedding_service.embed_text(policy["content"])

    document = {
        **policy,
        "embedding": embedding,
    }

    response = client.index(
        index="acme-policies-vectors",
        id=policy["policy_id"],
        body=document,
        refresh="wait_for",
    )

    print(
        f"Indexed: {policy['policy_id']} - "
        f"{policy['title']} ({response['result']})"
    )

print("\nPolicy ingestion completed.")
