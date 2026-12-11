from dataclasses import dataclass


@dataclass
class Chunk:
    text: str
    doc_id: str
    chunk_index: int
    char_start: int
    char_end: int


def fixed_char_chunk(
    text: str,
    doc_id: str,
    chunk_size: int = 512,
    overlap: int = 64,
) -> list[Chunk]:
    """
    Split text into fixed-size character chunks with overlap.
    Fast and predictable, but may cut mid-sentence.
    """
    if overlap >= chunk_size:
        raise ValueError("Parameter 'overlap' harus lebih kecil dari 'chunk_size'.")

    chunks = []
    start = 0
    idx = 0

    while start < len(text):
        end = min(start + chunk_size, len(text))
        chunks.append(
            Chunk(
                text=text[start:end],
                doc_id=doc_id,
                chunk_index=idx,
                char_start=start,
                char_end=end,
            )
        )
        # Berhenti jika sudah mencapai akhir teks
        if end == len(text):
            break

        idx += 1
        start += chunk_size - overlap

    return chunks


if __name__ == "__main__":
    print("=" * 60)
    print("MODULE 15.2 - STRATEGY 1: FIXED-SIZE CHARACTER CHUNKING")
    print("=" * 60)

    sample = "Large language models have changed AI. " * 20
    chunks = fixed_char_chunk(sample, "doc_001", chunk_size=200, overlap=30)

    print(f"Total panjang teks : {len(sample)} karakter")
    print(f"Total chunks       : {len(chunks)}")
    print(f"First chunk [0]    : '{chunks[0].text[:60]}...' (char {chunks[0].char_start}-{chunks[0].char_end})")
    print(f"Last chunk  [-1]   : '{chunks[-1].text[:60]}...' (char {chunks[-1].char_start}-{chunks[-1].char_end})")