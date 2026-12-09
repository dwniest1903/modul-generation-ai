from transformers import pipeline


def extract_entities_from_corpus(texts: list[str]) -> dict[str, list[str]]:
    ner_pipeline = pipeline(
        task="ner",
        model="dbmdz/bert-large-cased-finetuned-conll03-english",
        aggregation_strategy="simple",
        device=-1,
    )

    extracted = {"PERSON": set(), "ORG": set(), "LOC": set()}

    # Mapping entity group dari model ke kategori yang diminta
    tag_map = {"PER": "PERSON", "ORG": "ORG", "LOC": "LOC"}

    for text in texts:
        entities = ner_pipeline(text)
        for ent in entities:
            group = tag_map.get(ent["entity_group"])
            if group in extracted:
                extracted[group].add(ent["word"].strip())

    # Konversi set ke list terurut
    return {k: sorted(list(v)) for k, v in extracted.items()}


print("\n=== EXERCISE 3: Extract Entities from Corpus ===")
sample_corpus = [
    "Jensen Huang spoke at NVIDIA headquarters in Santa Clara.",
    "Satya Nadella announced new features for Microsoft in Redmond.",
    "Demis Hassabis leads DeepMind in London.",
]

entity_map = extract_entities_from_corpus(sample_corpus)
for entity_type, values in entity_map.items():
    print(f"{entity_type:8s} : {values}")