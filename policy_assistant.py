import re
from pathlib import Path
from collections import Counter

import pandas as pd
import chromadb
import mock_llm

from chromadb.utils import embedding_functions
from llm_client import call_llm

BASE_DIR = Path(__file__).resolve().parent

POLICY_DIR = BASE_DIR / "data" / "policies"
DATA_DIR = BASE_DIR / "data" / "raw"
OUTPUT_DIR = BASE_DIR / "outputs"

CHUNK_SIZE = 400
CHUNK_OVERLAP = 60
TOP_K = 3

collection = None
def chunk_text(text, size=400, overlap=60):
    """Split text into overlapping character-based chunks."""

    if size <= 0 or overlap < 0 or overlap >= size:
        raise ValueError("Invalid chunk size or overlap")

    chunks = []
    step = size - overlap

    start = 0

    while start + overlap < len(text):

        chunk = text[start:start + size]

        chunks.append(chunk)

        start += step

    return chunks

def load_policies():
    """Load all policy documents into a dictionary."""
    policies = {}
    for path in sorted(POLICY_DIR.glob("*.txt")):
        policies[path.name] = path.read_text(encoding="utf-8")
    return policies

def prepare_chunks(size=400, overlap=60):
    """Prepare document chunks, unique IDs and metadata."""
    policies = load_policies()
    documents = []
    ids = []
    metadatas = []

    for filename, text in policies.items():
        chunks = chunk_text(text, size, overlap)
        for index, chunk in enumerate(chunks):
            documents.append(chunk)
            ids.append(f"{filename}_{index}")
            metadatas.append({
                "source": filename,
                "chunk": index
            })
    return documents, ids, metadatas

embedding_function = (
    embedding_functions.SentenceTransformerEmbeddingFunction(
        model_name="all-MiniLM-L6-v2"
    )
)

client = chromadb.Client()

def build_collection(size=400, overlap=60):
    """Create and populate a cosine-based vector collection."""
    global collection
    collection_name = f"policies_{size}_{overlap}"
    existing_names = [
        item.name
        for item in client.list_collections()
    ]
    if collection_name in existing_names:
        client.delete_collection(name=collection_name)
    collection = client.create_collection(
        name=collection_name,
        embedding_function=embedding_function,
        metadata={"hnsw:space": "cosine"}
    )

    documents, ids, metadatas = prepare_chunks(size, overlap)
    collection.add(
        documents=documents,
        ids=ids,
        metadatas=metadatas
    )

    counts = Counter(metadata["source"] for metadata in metadatas)

    print("\nDOCUMENT CHUNK SUMMARY")
    print("=" * 50)

    for source, count in counts.items():
        print(f"{source}: {count}")

    print("\nTotal chunks:", collection.count())
    return collection

def retrieve(query, k=3):
    """Retrieve the top-k most similar policy chunks."""
    if collection is None:
        build_collection()

    results = collection.query(
        query_texts=[query],
        n_results=k,
        include=["documents", "metadatas", "distances"]
    )
    retrieved = []

    for text, metadata, distance in zip(
        results["documents"][0],
        results["metadatas"][0],
        results["distances"][0]
    ):
        similarity = 1 - distance
        retrieved.append({
            "source": metadata["source"],
            "similarity": similarity,
            "text": text
        })
    return retrieved

def get_words(text):
    """Return unique lowercase words excluding stop words."""
    return set(re.findall(r"[a-z]+", text.lower())) - mock_llm.STOP


def keyword_baseline(question):
    """Return the policy with the most shared keywords."""
    policies = load_policies()
    question_words = get_words(question)
    scores = {}
    for filename, text in policies.items():
        policy_words = get_words(text)
        scores[filename] = len(
            question_words & policy_words
        )

    return sorted(
        scores,
        key=lambda name: (-scores[name], name)
    )[0]

def evaluate_retrieval():
    """Evaluate semantic retrieval and keyword matching."""
    questions = pd.read_csv(DATA_DIR / "policy_eval.csv")

    print("\nEvaluation columns:")
    print(questions.columns.tolist())

    rows = []
    for row in questions.itertuples(index=False):
        question = row.question
        expected_file = (
            str(row.expected_file).strip()
            if pd.notna(row.expected_file)
            else ""
        )
        chunks = retrieve(question, k=3)
        sources = [chunk["source"] for chunk in chunks]
        answerable = (expected_file in load_policies())

        rows.append({
            "question": question,
            "expected_file": expected_file,
            "answerable": answerable,
            "top1_source": sources[0],
            "top1_similarity": chunks[0]["similarity"],
            "hit_at_1": expected_file == sources[0],
            "hit_at_3": expected_file in sources,
            "keyword_source": keyword_baseline(question)
        })

    results = pd.DataFrame(rows)

    answerable = results[results["answerable"]]
    unanswerable = results[~results["answerable"]]

    keyword_correct = (
        answerable["keyword_source"]
        == answerable["expected_file"]
    ).sum()

    print("\nRETRIEVAL EVALUATION")
    print("=" * 50)

    print("Total questions:", len(results))
    print("Answerable:", len(answerable))
    print("Unanswerable:", len(unanswerable))

    print("Top-1 hits:", answerable["hit_at_1"].sum())
    print("Top-3 hits:", answerable["hit_at_3"].sum())
    print("Keyword baseline hits:", keyword_correct)

    print("\nAnswerable similarity statistics:")

    print(
        answerable["top1_similarity"]
        .agg(["min", "max", "mean"])
    )

    print("\nUnanswerable questions:")

    print(
        unanswerable[
            [
                "question",
                "top1_source",
                "top1_similarity"
            ]
        ].to_string(index=False)
    )
    return results

# Add threshold and prompt configuration
SIMILARITY_THRESHOLD = 0.3188475
FALLBACK_RESPONSE = ("I don't have enough information to answer that.")

GROUNDED_PROMPT = """
POLICY ASSISTANT.You are a Tata Play customer support assistant.
Answer the question using only the context provided.
Do not invent information.If the context does not contain enough information,
respond with: I don't have enough information to answer that.""".strip()

UNGROUNDED_PROMPT = ("POLICY ASSISTANT. Answer the question.")

def format_context(chunks):
    """Format retrieved chunks with their source filenames."""
    return "\n\n".join(
        f"[{chunk['source']}]\n{chunk['text']}"
        for chunk in chunks
    )

def answer(question):
    """Generate a grounded answer using retrieved policies."""
    chunks = retrieve(question, k=TOP_K)
    best_similarity = chunks[0]["similarity"]
    if best_similarity < SIMILARITY_THRESHOLD:
        return FALLBACK_RESPONSE, []
    context = format_context(chunks)
    messages = [
        {
            "role": "system",
            "content": GROUNDED_PROMPT
        },
        {
            "role": "user",
            "content": (
                f"CONTEXT:\n{context}"
                f"\nQUESTION:\n{question}"
            )
        }
    ]

    response = call_llm(messages)
    sources = list(dict.fromkeys(chunk["source"] for chunk in chunks))
    return response, sources

def ungrounded_answer(question):
    """Generate an answer without retrieved policy context."""
    messages = [
        {
            "role": "system",
            "content": UNGROUNDED_PROMPT
        },
        {
            "role": "user",
            "content": question
        }
    ]

    return call_llm(messages)

def normalize_text(text):
    """Normalize case and whitespace for fact comparison."""
    return " ".join(str(text).lower().split())


def contains_fact(text, expected_fact):
    """Check whether the expected fact appears in the text."""
    if pd.isna(expected_fact):
        return False
    fact = normalize_text(expected_fact)
    return bool(fact) and fact in normalize_text(text)

def evaluate_answers():
    """Compare grounded and ungrounded policy answers."""
    questions = pd.read_csv(DATA_DIR / "policy_eval.csv")

    mock_llm.reset()
    rows = []
    grounded_correct = 0
    ungrounded_correct = 0
    fallback_correct = 0
    answerable_count = 0
    unanswerable_count = 0
    context_fact_hits = 0

    policies = load_policies()

    for row in questions.itertuples(index=False):
        question = row.question
        expected_file = (
            str(row.expected_file).strip()
            if pd.notna(row.expected_file)
            else ""
        )

        expected_fact = row.expected_fact
        chunks = retrieve(question, k=TOP_K)
        sources = [chunk["source"] for chunk in chunks]

        grounded, grounded_sources = answer(question)
        ungrounded = ungrounded_answer(question)

        is_answerable = expected_file in policies
        if is_answerable:
            answerable_count += 1
            fact_in_context = any(
                contains_fact(
                    chunk["text"],
                    expected_fact
                )
                for chunk in chunks
            )

            context_fact_hits += fact_in_context
            grounded_hit = contains_fact(grounded, expected_fact)
            ungrounded_hit = contains_fact(ungrounded, expected_fact)

            grounded_correct += grounded_hit
            ungrounded_correct += ungrounded_hit

            if not grounded_hit:
                print("\nFACT MISMATCH")
                print("Question:", question)
                print("Expected:", expected_fact)
                print("Actual:", grounded)

        else:
            unanswerable_count += 1
            fallback_correct += (
                grounded == FALLBACK_RESPONSE
            )

        rows.append({
            "question": question,
            "expected_file": expected_file,
            "top1_source": sources[0],
            "top1_similarity": chunks[0]["similarity"],
            "hit_at_3": expected_file in sources,
            "grounded_answer": grounded,
            "ungrounded_answer": ungrounded
        })

    results = pd.DataFrame(rows)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    output_file = OUTPUT_DIR / "rag_eval.csv"
    results.to_csv(output_file, index=False)

    print("\nRAG ANSWER EVALUATION")
    print("=" * 50)

    print("Answerable questions:", answerable_count)
    print("Unanswerable questions:", unanswerable_count)

    print("Expected facts in top-3 context:", context_fact_hits)

    print("Correct grounded answers:", grounded_correct)
    print("Correct ungrounded answers:", ungrounded_correct)
    print("Correct fallback answers:", fallback_correct)
    print("Unique ungrounded answers:", results["ungrounded_answer"].nunique())
    print("\nUngrounded response:")
    print(results["ungrounded_answer"].iloc[0])
    print("\nSaved:", output_file)
    return results

def compare_chunk_sizes():
    """Compare retrieval and answer quality for two chunk sizes."""
    questions = pd.read_csv(DATA_DIR / "policy_eval.csv")
    policies = load_policies()
    configurations = [(400, 60), (200, 30)]

    comparison = []
    for size, overlap in configurations:
        build_collection(size=size, overlap=overlap)
        mock_llm.reset()

        context_hits = 0
        answer_hits = 0
        total = 0

        for row in questions.itertuples(index=False):
            if row.expected_file not in policies:
                continue
            total += 1
            chunks = retrieve(row.question, k=TOP_K)

            fact_found = any(
                contains_fact(
                    chunk["text"],
                    row.expected_fact
                )
                for chunk in chunks
            )

            context_hits += fact_found
            response, sources = answer(row.question)
            answer_correct = contains_fact(response, row.expected_fact)
            answer_hits += answer_correct
            if not fact_found or not answer_correct:

                print("\nCHUNK EXPERIMENT MISMATCH")
                print("Configuration:", size, overlap)
                print("Question:", row.question)
                print("Expected fact:", row.expected_fact)
                print("Fact in context:", fact_found)
                print("Generated answer:", response)

        comparison.append({
            "chunk_size": size,
            "overlap": overlap,
            "total_chunks": collection.count(),
            "answerable_questions": total,
            "facts_in_top3": context_hits,
            "correct_grounded_answers": answer_hits
        })

    comparison_df = pd.DataFrame(comparison)
    print("\nCHUNK SIZE COMPARISON")
    print("=" * 60)
    print(comparison_df.to_string(index=False))
    # Restore the original collection for subsequent use.
    build_collection(size=CHUNK_SIZE, overlap=CHUNK_OVERLAP)
    return comparison_df

def main():
    """Run the complete policy retrieval and RAG evaluation."""
    build_collection(size=CHUNK_SIZE, overlap=CHUNK_OVERLAP)
    evaluate_retrieval()
    evaluate_answers()
    compare_chunk_sizes()

if __name__ == "__main__":
    main()
