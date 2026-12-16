from qdrant_client import QdrantClient
from sentence_transformers import SentenceTransformer
import os

from sympy import true

os.environ["NO_PROXY"]="127.0.0.1,localhost"
os.environ["NO_PROXY"]="127.0.0.1,localhost"
client=QdrantClient(
    url="http://localhost:6333"
)
model=SentenceTransformer("intfloat/multilingual-e5-base")
while True:
    
    query=input("inter query:")
    if query=="exit":
        break
    else:
        query_embeded=model.encode(
            f"query:{query}",
            normalize_embeddings=True
            )
        results=client.query_points(
            collection_name="parents_child_test",
            query=query_embeded.tolist(),
            limit=3,
            with_payload=True
            )
        for point in results.points:
            print(point.score)
            print(point.payload["doc_id"])