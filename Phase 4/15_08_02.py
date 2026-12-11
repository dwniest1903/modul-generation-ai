from dataclasses import dataclass
import re


@dataclass
class Chunk:
    text: str
    doc_id: str
    chunk_index: int


@dataclass
class ScoredChunk:
    chunk: Chunk
    quality_score: float
    avg_sentence_len: float
    vocab_richness: float
    ends_cleanly: bool


class ChunkQualityScorer:
    """
    Menilai kualitas chunk berdasarkan:
    1. Rata-rata panjang kalimat (bobot 30%)
    2. Kekayaan kosakata / unique words ratio (bobot 30%)
    3. Apakah chunk berakhir di akhir kalimat secara utuh (bobot 40%)
    """

    def score(self, chunk: Chunk) -> ScoredChunk:
        text = chunk.text.strip()
        if not text:
            return ScoredChunk(chunk, 0.0, 0.0, 0.0, False)

        # 1. Hitung kata & kekayaan kosakata
        words = re.findall(r"\b\w+\b", text.lower())
        total_words = len(words)
        unique_words = len(set(words))
        vocab_richness = (unique_words / total_words) if total_words > 0 else 0.0

        # 2. Hitung rata-rata panjang kalimat
        sentences = [s.strip() for s in re.split(r"[.!?]+", text) if s.strip()]
        num_sentences = max(1, len(sentences))
        avg_sentence_len = total_words / num_sentences

        # Skor panjang kalimat optimal (10 - 25 kata -> skor penuh 1.0)
        if 8 <= avg_sentence_len <= 30:
            sent_len_score = 1.0
        elif avg_sentence_len < 8:
            sent_len_score = max(0.0, avg_sentence_len / 8.0)
        else:
            sent_len_score = max(0.0, 1.0 - ((avg_sentence_len - 30) / 30.0))

        # 3. Cek apakah diakhiri tanda baca akhir kalimat
        ends_cleanly = text[-1] in {".", "!", "?", '"', "'"}
        ending_score = 1.0 if ends_cleanly else 0.0

        # Total skor tertimbang
        total_score = (
            (0.30 * sent_len_score)
            + (0.30 * min(1.0, vocab_richness / 0.6))
            + (0.40 * ending_score)
        )

        return ScoredChunk(
            chunk=chunk,
            quality_score=round(total_score, 3),
            avg_sentence_len=round(avg_sentence_len, 1),
            vocab_richness=round(vocab_richness, 3),
            ends_cleanly=ends_cleanly,
        )

    def filter_chunks(
        self, chunks: list[Chunk], threshold: float = 0.65
    ) -> list[ScoredChunk]:
        scored = [self.score(c) for c in chunks]
        return [s for s in scored if s.quality_score >= threshold]


if __name__ == "__main__":
    print("=" * 60)
    print("EXERCISE 2: CHUNK QUALITY SCORER & FILTERING")
    print("=" * 60)

    sample_chunks = [
        Chunk(
            "Retrieval-Augmented Generation grounds LLM answers using external documents. This reduces hallucinations significantly.",
            "doc_1",
            0,
        ),
        Chunk(
            "Vector databases store embeddings and allow fast similarity search across millions of",  # Terpotong di tengah kalimat
            "doc_1",
            1,
        ),
        Chunk(
            "test test test test test test test test test test.",  # Vocabulary richness sangat rendah
            "doc_2",
            0,
        ),
        Chunk(
            "Reranking models re-score initial retrieval candidates to improve precision at the top ranks.",
            "doc_3",
            0,
        ),
    ]

    scorer = ChunkQualityScorer()
    THRESHOLD = 0.65

    print(f"Evaluasi seluruh chunks (Threshold = {THRESHOLD}):\n")
    for c in sample_chunks:
        res = scorer.score(c)
        status = "PASS" if res.quality_score >= THRESHOLD else "DROP"
        print(
            f"[{status}] Score: {res.quality_score:.3f} | "
            f"CleanEnd: {str(res.ends_cleanly):<5} | "
            f"Vocab: {res.vocab_richness:.2f} | "
            f"AvgSent: {res.avg_sentence_len}w -> '{c.text[:45]}...'"
        )

    passed = scorer.filter_chunks(sample_chunks, threshold=THRESHOLD)
    print(f"\nTotal lolos filter: {len(passed)} dari {len(sample_chunks)} chunks.")