import time
import numpy as np
import chromadb
import ollama


# Helper Embedding Lokal
def embed_local(texts: list[str]) -> list[list[float]]:
    return [
        ollama.embeddings(model="nomic-embed-text", prompt=t)["embedding"]
        for t in texts
    ]


class VectorDBBenchmark:

    def __init__(self, collection_name="benchmark_coll"):
        self.client = chromadb.Client()  # In-memory untuk pengujian benchmark
        self.collection = self.client.get_or_create_collection(
            name=collection_name, metadata={"hnsw:space": "cosine"}
        )

    def prepare_data(self, num_docs=1000):
        print(f"Menyiapkan {num_docs} dokumen dummy...")
        docs = [
            f"Dokumen sampel nomor {i} berisi informasi tentang topik GenAI dan RAG."
            for i in range(num_docs)
        ]
        ids = [f"doc_{i}" for i in range(num_docs)]

        # Generate dummy vector berdimensi 768 agar benchmark insert berjalan cepat
        np.random.seed(42)
        dummy_embeddings = np.random.randn(num_docs, 768).tolist()

        self.collection.add(
            ids=ids, documents=docs, embeddings=dummy_embeddings
        )
        print("Data berhasil dimasukkan ke ChromaDB.")

    def run_benchmark(self, num_queries=100):
        print(f"Menjalankan {num_queries} queries benchmark...")
        np.random.seed(99)
        dummy_query_vectors = np.random.randn(num_queries, 768).tolist()

        latencies = []
        start_total = time.perf_counter()

        for q_vec in dummy_query_vectors:
            t0 = time.perf_counter()
            self.collection.query(query_embeddings=[q_vec], n_results=5)
            t1 = time.perf_counter()
            latencies.append((t1 - t0) * 1000)  # ms

        total_time = time.perf_counter() - start_total

        avg_latency = np.mean(latencies)
        p95_latency = np.percentile(latencies, 95)
        throughput = num_queries / total_time

        print("\n=== BENCHMARK RESULTS ===")
        print(f"Average Latency : {avg_latency:.2f} ms")
        print(f"95th Percentile : {p95_latency:.2f} ms")
        print(f"Throughput      : {throughput:.2f} queries/sec")


print("=== EXERCISE 1 ===")
bench = VectorDBBenchmark()
bench.prepare_data(1000)
bench.run_benchmark(100)