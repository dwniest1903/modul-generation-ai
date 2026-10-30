import json
import chromadb


def export_collection_to_json(
    client: chromadb.Client, collection_name: str, output_file: str
):
    coll = client.get_collection(collection_name)
    data = coll.get(include=["documents", "embeddings", "metadatas"])

    export_list = []
    for doc_id, doc, embed, meta in zip(
        data["ids"], data["documents"], data["embeddings"], data["metadatas"]
    ):
        export_list.append({
            "id": doc_id,
            "text": doc,
            "embedding": embed if isinstance(embed, list) else embed.tolist(),
            "metadata": meta,
        })

    with open(output_file, "w", encoding="utf-8") as f:
        json.dump(export_list, f, indent=2)

    print(
        f"Koleksi '{collection_name}' berhasil diekspor ke file '{output_file}' ({len(export_list)} item)."
    )


def import_collection_from_json(
    client: chromadb.Client, collection_name: str, input_file: str
):
    with open(input_file, "r", encoding="utf-8") as f:
        import_list = json.load(f)

    coll = client.get_or_create_collection(
        name=collection_name, metadata={"hnsw:space": "cosine"}
    )

    ids = [item["id"] for item in import_list]
    documents = [item["text"] for item in import_list]
    embeddings = [item["embedding"] for item in import_list]
    metadatas = [item["metadata"] for item in import_list]

    coll.upsert(
        ids=ids,
        documents=documents,
        embeddings=embeddings,
        metadatas=metadatas,
    )
    print(
        f"File '{input_file}' berhasil diimpor ke koleksi '{collection_name}' ({coll.count()} total dokumen)."
    )


print("\n=== EXERCISE 4 ===")
client = chromadb.Client()

# 1. Buat Koleksi Asal
src_coll = client.get_or_create_collection("original_coll")
src_coll.add(
    ids=["doc1"],
    documents=["Sample text for export/import benchmark."],
    embeddings=[[0.1] * 768],
    metadatas=[{"env": "test"}],
)

# 2. Export ke JSON
export_file = "chroma_backup.json"
export_collection_to_json(client, "original_coll", export_file)

# 3. Import ke Koleksi Baru (Restored)
import_collection_from_json(client, "restored_coll", export_file)