
import chromadb
from sentence_transformers import SentenceTransformer

from config import (
    CHROMA_DIR,
    EMBEDDING_MODEL,
    COLLECTION_NAME,
    TOP_K
)


class Retriever:

    def __init__(self):
        self.model = SentenceTransformer(EMBEDDING_MODEL)

        self.client = chromadb.PersistentClient(
            path=str(CHROMA_DIR)
        )

        self.collection = self.client.get_collection(
            name=COLLECTION_NAME
        )

    def retrieve(self, question):

        if not question.strip():
            return []

        count = self.collection.count()

        if count == 0:
            return []

        query = (
            "Represent this sentence for searching "
            "relevant passages: " + question
        )

        query_embedding = self.model.encode(
            query,
            normalize_embeddings=True
        )

        results = self.collection.query(
            query_embeddings=[query_embedding.tolist()],
            n_results=min(TOP_K, count),
            include=["documents", "metadatas", "distances"]
        )

        chunks = []

        for i in range(len(results["ids"][0])):

            chunk = {
                "chunk_id": results["ids"][0][i],
                "text": results["documents"][0][i],
                "metadata": results["metadatas"][0][i],
                "score": 1 - results["distances"][0][i]
            }

            chunks.append(chunk)

        return chunks


def main():

    print("Loading retriever...")
    retriever = Retriever()

    while True:

        question = input("\nEnter question: ").strip()

        if question.lower() == "exit":
            break

        if not question:
            continue

        chunks = retriever.retrieve(question)

        for rank, chunk in enumerate(chunks, start=1):

            print("\n" + "-" * 50)
            print("Rank:", rank)
            print("Chunk ID:", chunk["chunk_id"])
            print("Source:", chunk["metadata"]["source"])
            print("Page:", chunk["metadata"]["page"])
            print("Similarity:", round(chunk["score"], 4))
            print("Text:", chunk["text"])


if __name__ == "__main__":
    main()
