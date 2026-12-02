
import json
import chromadb

from sentence_transformers import SentenceTransformer

from config import (
    OUTPUTS_DIR,
    CHROMA_DIR,
    EMBEDDING_MODEL,
    COLLECTION_NAME
)


def load_chunks():

    input_file = OUTPUTS_DIR / "chunks.json"

    with open(input_file, "r", encoding="utf-8") as file:
        chunks = json.load(file)

    return chunks


def generate_embeddings(chunks, model):

    texts = [chunk["text"] for chunk in chunks]

    # Validate token length before embedding
    for chunk in chunks:

        tokens = model.tokenizer(
            chunk["text"],
            truncation=False
        )["input_ids"]

        if len(tokens) > model.max_seq_length:

            raise ValueError(
                f"{chunk['chunk_id']} exceeds model token limit"
            )

    print("All chunks passed token length validation")

    embeddings = model.encode(
        texts,
        batch_size=16,
        show_progress_bar=True,
        normalize_embeddings=True
    )

    return embeddings


def store_embeddings(chunks, embeddings):

    client = chromadb.PersistentClient(
        path=str(CHROMA_DIR)
    )

    existing = client.list_collections()

    if any(c.name == COLLECTION_NAME for c in existing):

        client.delete_collection(COLLECTION_NAME)

    collection = client.create_collection(
        name=COLLECTION_NAME,
        configuration={
            "hnsw": {
                "space": "cosine"
            }
        }
    )

    ids = []
    texts = []
    metadatas = []

    for chunk in chunks:

        ids.append(chunk["chunk_id"])

        texts.append(chunk["text"])

        metadatas.append({
            "source": chunk["source"],
            "page": chunk["page"] or 0,
            "section": chunk["section"],
            "parser": chunk["parser"],
            "content_type": chunk["content_type"],
            "token_count": chunk["token_count"]
        })

    collection.add(
        ids=ids,
        documents=texts,
        embeddings=embeddings.tolist(),
        metadatas=metadatas
    )

    return collection


def main():

    chunks = load_chunks()

    print(f"Total chunks loaded: {len(chunks)}")

    print("Loading embedding model...")

    model = SentenceTransformer(EMBEDDING_MODEL)

    print("Generating embeddings...")

    embeddings = generate_embeddings(chunks, model)

    print(f"Embedding shape: {embeddings.shape}")

    print("Storing embeddings in ChromaDB...")

    collection = store_embeddings(chunks, embeddings)

    print(f"Total stored chunks: {collection.count()}")

    print(f"Database location: {CHROMA_DIR}")

    print("Vector database created successfully!")


if __name__ == "__main__":
    main()
