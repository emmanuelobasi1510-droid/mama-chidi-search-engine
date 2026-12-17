"""Semantic search vs keyword search for Mama Chidi Kitchen.

Tasks:
  1. Load 10 FAQs and 8 background sentences (see data.py).
  2. Train Word2Vec on FAQs + background sentences, build mean sentence
     vectors, and store ONLY the FAQs in a ChromaDB collection with cosine
     distance.
  3. Run 4 customer questions through semantic and keyword search and
     compare the results.
  Bonus: return a fallback message when the best match is too far away.

Run with Python 3.11 (gensim + chromadb are installed there):
    py -3.11 -u search_engine.py
"""

import json
import re
from pathlib import Path

import chromadb
import numpy as np
from gensim.models import Word2Vec

from data import (
    BACKGROUND_SENTENCES,
    FAQS,
    OUT_OF_SCOPE_QUESTIONS,
    TEST_QUESTIONS,
)

# ---------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------

VECTOR_SIZE = 50
WINDOW = 10
EPOCHS = 300
SEED = 42

# Small English stopword list. Stopwords are removed before averaging word
# vectors and before keyword matching so that words like "you", "do" and
# "the" (which appear in nearly every FAQ) do not dominate the comparison.
STOPWORDS = {
    "a", "an", "the", "i", "my", "me", "you", "your", "we", "our", "to", "of",
    "in", "on", "at", "is", "are", "am", "do", "does", "can", "could", "how",
    "what", "when", "where", "which", "who", "why", "and", "or", "for", "with",
    "be", "get", "it", "this", "that", "from", "by", "have", "has", "will",
    "if", "about", "any", "there", "their", "them", "he", "she", "his", "her",
    "then", "than", "so", "but", "not", "no", "yes", "here", "up", "down", "out",
}

# Bonus: if the closest FAQ has cosine distance above this limit, we refuse
# to guess. See REPORT.md for how this value was chosen.
DISTANCE_LIMIT = 0.45
FALLBACK_MESSAGE = "I'm not sure, please contact support"

# Extra on-topic questions used only to check that DISTANCE_LIMIT accepts
# genuine in-domain matches.
CALIBRATION_QUESTIONS = [
    "can you deliver to my house",
    "do you cook for weddings",
    "where is your kitchen",
    "what if my food is cold when it arrives",
]

COLLECTION_NAME = "mama_chidi_faqs"
DB_PATH = Path(__file__).resolve().parent / "chroma_db"


# ---------------------------------------------------------------------------
# Text helpers
# ---------------------------------------------------------------------------

def tokenize(text):
    """Lowercase and split into words, dropping all punctuation."""
    return re.findall(r"[a-z0-9]+", text.lower())


def content_tokens(text):
    """Tokens that carry meaning (stopwords removed)."""
    return [w for w in tokenize(text) if w not in STOPWORDS]


def sentence_vector(text, model):
    """Mean Word2Vec vector of the known content words in a sentence.

    Returns None when the model knows none of the words in the text.
    """
    words = [w for w in content_tokens(text) if w in model.wv]
    if not words:
        return None
    vectors = np.array([model.wv[w] for w in words], dtype=np.float32)
    return vectors.mean(axis=0)


# ---------------------------------------------------------------------------
# Task 2: train Word2Vec + store FAQs in ChromaDB
# ---------------------------------------------------------------------------

def train_word2vec():
    """Train one Word2Vec model on the FAQs and background sentences together."""
    sentences = [tokenize(f["text"]) for f in FAQS]
    sentences += [tokenize(s) for s in BACKGROUND_SENTENCES]
    model = Word2Vec(
        sentences=sentences,
        vector_size=VECTOR_SIZE,
        window=WINDOW,
        min_count=1,
        workers=1,
        sg=1,          # skip-gram works well on a tiny corpus
        epochs=EPOCHS,
        seed=SEED,
    )
    return model


def build_collection(model):
    """Create a cosine-distance ChromaDB collection containing ONLY the FAQs."""
    client = chromadb.PersistentClient(path=str(DB_PATH))
    try:
        client.delete_collection(COLLECTION_NAME)
    except Exception:
        pass  # collection did not exist yet

    collection = client.create_collection(
        name=COLLECTION_NAME,
        configuration={"hnsw": {"space": "cosine"}},
    )

    ids = []
    documents = []
    embeddings = []
    metadatas = []

    for faq in FAQS:
        vec = sentence_vector(faq["text"], model)
        assert vec is not None, f"FAQ {faq['id']} has no known words"
        ids.append(faq["id"])
        documents.append(faq["text"])
        embeddings.append(vec.tolist())
        metadatas.append({"category": faq["category"]})

    collection.add(
        ids=ids,
        documents=documents,
        embeddings=embeddings,
        metadatas=metadatas,
    )
    return collection


# ---------------------------------------------------------------------------
# Search functions
# ---------------------------------------------------------------------------

def semantic_search(question, model, collection, n_results=3):
    """Return top semantic matches with cosine distances.

    If no content word is known, or the closest match is farther than
    DISTANCE_LIMIT, the fallback message is returned instead of a result.
    """
    query_vector = sentence_vector(question, model)
    known_words = [w for w in content_tokens(question) if w in model.wv]

    if query_vector is None:
        return {
            "question": question,
            "known_words": known_words,
            "fallback": True,
            "message": FALLBACK_MESSAGE,
            "top": [],
            "distance": None,
        }

    result = collection.query(
        query_embeddings=[query_vector.tolist()],
        n_results=n_results,
        include=["documents", "metadatas", "distances"],
    )

    top = []
    for i in range(len(result["ids"][0])):
        top.append(
            {
                "id": result["ids"][0][i],
                "category": result["metadatas"][0][i]["category"],
                "document": result["documents"][0][i],
                "distance": float(result["distances"][0][i]),
            }
        )

    best_distance = top[0]["distance"]
    if best_distance > DISTANCE_LIMIT:
        return {
            "question": question,
            "known_words": known_words,
            "fallback": True,
            "message": FALLBACK_MESSAGE,
            "top": top,
            "distance": best_distance,
        }

    return {
        "question": question,
        "known_words": known_words,
        "fallback": False,
        "message": None,
        "top": top,
        "distance": best_distance,
    }


def keyword_search(question):
    """Simple keyword baseline: count shared content words with each FAQ.

    Ties are broken by FAQ id (faq_01 first). If no FAQ shares any content
    word with the question, there is no keyword match.
    """
    query_words = set(content_tokens(question))
    scored = []
    for faq in FAQS:
        faq_words = set(content_tokens(faq["text"]))
        overlap = query_words & faq_words
        scored.append(
            {
                "id": faq["id"],
                "category": faq["category"],
                "score": len(overlap),
                "matched_words": sorted(overlap),
            }
        )
    scored.sort(key=lambda row: (-row["score"], row["id"]))

    top_score = scored[0]["score"]
    if top_score == 0:
        return {"question": question, "match": None, "top": scored[:3]}
    return {"question": question, "match": scored[0], "top": scored[:3]}


# ---------------------------------------------------------------------------
# Output helpers
# ---------------------------------------------------------------------------

def faq_label(faq_id):
    for faq in FAQS:
        if faq["id"] == faq_id:
            return f"{faq_id} ({faq['category']})"
    return faq_id


def main():
    print("=" * 78)
    print("TASK 1: DATA")
    print("=" * 78)
    print(f"FAQs: {len(FAQS)}")
    for faq in FAQS:
        print(f"  {faq['id']} [{faq['category']}] {faq['text']}")
    print(f"Background sentences: {len(BACKGROUND_SENTENCES)}")
    for i, sentence in enumerate(BACKGROUND_SENTENCES, 1):
        print(f"  bg_{i}: {sentence}")

    print()
    print("=" * 78)
    print("TASK 2: SEARCH ENGINE")
    print("=" * 78)
    model = train_word2vec()
    print(f"Word2Vec trained on {len(FAQS) + len(BACKGROUND_SENTENCES)} sentences "
          f"(10 FAQs + 8 background)")
    print(f"Parameters: vector_size={VECTOR_SIZE}, window={WINDOW}, "
          f"min_count=1, sg=1, epochs={EPOCHS}, seed={SEED}")
    print(f"Vocabulary size: {len(model.wv)} words")

    collection = build_collection(model)
    space = collection.configuration["hnsw"]["space"]
    print(f"ChromaDB collection: {COLLECTION_NAME}")
    print(f"  stored items: {collection.count()} (FAQs only)")
    print(f"  distance space: {space}")
    print("FAQ vectors (first 3 numbers shown):")
    for faq in FAQS:
        vec = sentence_vector(faq["text"], model)
        print(f"  {faq['id']}: [{vec[0]:.4f}, {vec[1]:.4f}, {vec[2]:.4f}, ...]")

    print()
    print("=" * 78)
    print("TASK 3: TEST QUESTIONS")
    print("=" * 78)
    results = []
    print("| Question | Expected FAQ | Semantic top result | Keyword top result | Which did better? |")
    print("|---|---|---|---|---|")

    for item in TEST_QUESTIONS:
        question = item["question"]
        expected = item["expected_faq"]
        sem = semantic_search(question, model, collection)
        kw = keyword_search(question)

        if sem["fallback"]:
            sem_result = f"fallback: {sem['message']}"
            sem_ok = False
        else:
            sem_top = sem["top"][0]
            sem_result = f"{faq_label(sem_top['id'])} d={sem_top['distance']:.3f}"
            sem_ok = sem_top["id"] == expected

        if kw["match"] is None:
            kw_result = "no match"
            kw_ok = False
        else:
            kw_top = kw["match"]
            kw_result = f"{faq_label(kw_top['id'])} ({kw_top['score']} matched)"
            kw_ok = kw_top["id"] == expected

        if sem_ok and not kw_ok:
            better = "Semantic"
        elif kw_ok and not sem_ok:
            better = "Keyword"
        elif sem_ok and kw_ok:
            better = "Tie (both correct)"
        else:
            better = "Neither"

        print(f"| {question} | {faq_label(expected)} | {sem_result} | {kw_result} | {better} |")

        results.append(
            {
                "question": question,
                "expected_faq": expected,
                "semantic": sem,
                "keyword": kw,
                "which_did_better": better,
            }
        )

    print()
    print("Detailed results:")
    for row in results:
        print(f"\nQ: {row['question']}")
        print(f"  expected: {faq_label(row['expected_faq'])}")
        sem = row["semantic"]
        print(f"  semantic known words: {sem['known_words']}")
        if sem["fallback"]:
            print(f"  semantic fallback: {sem['message']}")
        else:
            for rank, hit in enumerate(sem["top"], 1):
                print(f"  semantic #{rank}: {faq_label(hit['id'])} "
                      f"distance={hit['distance']:.4f} | {hit['document']}")
        kw = row["keyword"]
        if kw["match"] is None:
            print("  keyword: no match")
        else:
            print(f"  keyword top: {faq_label(kw['match']['id'])} "
                  f"score={kw['match']['score']} matched={kw['match']['matched_words']}")
            for rank, hit in enumerate(kw["top"][1:], 2):
                print(f"  keyword #{rank}: {faq_label(hit['id'])} "
                      f"score={hit['score']} matched={hit['matched_words']}")

    print()
    print("=" * 78)
    print("BONUS: DISTANCE LIMIT")
    print("=" * 78)
    calibration = []
    for question in CALIBRATION_QUESTIONS:
        sem = semantic_search(question, model, collection)
        if sem["top"]:
            calibration.append(
                {
                    "question": question,
                    "distance": sem["distance"],
                    "top_id": sem["top"][0]["id"],
                    "accepted": not sem["fallback"],
                }
            )
    print("On-topic calibration questions:")
    for row in calibration:
        print(f"  {row['question']!r}: best={faq_label(row['top_id'])} "
              f"distance={row['distance']:.4f} -> "
              f"{'answer' if row['accepted'] else 'fallback'}")
    if calibration:
        max_on_topic = max(row["distance"] for row in calibration)
        print(f"Maximum best distance on calibration questions: {max_on_topic:.4f}")
    test_distances = [
        row["semantic"]["distance"] for row in results
        if row["semantic"]["distance"] is not None and not row["semantic"]["fallback"]
    ]
    if test_distances:
        print(f"Maximum best distance on the four test questions: "
              f"{max(test_distances):.4f}")
    print(f"DISTANCE_LIMIT = {DISTANCE_LIMIT}")
    print(f"Fallback message: {FALLBACK_MESSAGE!r}")

    print("\nOut-of-scope demonstrations:")
    bonus_results = []
    for question in OUT_OF_SCOPE_QUESTIONS:
        sem = semantic_search(question, model, collection)
        if sem["fallback"]:
            print(f"  Q: {question!r}")
            if sem["distance"] is None:
                print("     known content words: none -> no vector -> fallback")
            else:
                print(f"     best distance={sem['distance']:.4f} > {DISTANCE_LIMIT} -> fallback")
            print(f"     print: {sem['message']!r}")
        else:
            hit = sem["top"][0]
            print(f"  Q: {question!r}")
            print(f"     best={faq_label(hit['id'])} distance={hit['distance']:.4f} "
                  f"<= {DISTANCE_LIMIT} -> returns result (not fallback)")
        bonus_results.append({"question": question, "semantic": sem})

    # Save results for reference.
    out_path = Path(__file__).resolve().parent / "results.json"
    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump(
            {
                "test_results": results,
                "calibration": calibration,
                "out_of_scope": bonus_results,
                "distance_limit": DISTANCE_LIMIT,
            },
            fh,
            indent=2,
        )
    print(f"\nResults saved to {out_path.name}")


if __name__ == "__main__":
    main()
