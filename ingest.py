import config
import pandas as pd
import numpy as np
import faiss
import json
import time
import re
import sys
from pathlib import Path
from sentence_transformers import SentenceTransformer


def load_and_merge():
    questions = pd.read_csv(config.QUESTIONS_CSV, encoding="ISO-8859-1", on_bad_lines="skip")
    answers = pd.read_csv(config.ANSWERS_CSV, encoding="ISO-8859-1", on_bad_lines="skip")
    tags = pd.read_csv(config.TAGS_CSV, encoding="ISO-8859-1", on_bad_lines="skip")

    print(f"Questions: {len(questions):,}")
    print(f"Answers: {len(answers):,}")
    print(f"Tags: {len(tags):,}")

    tags_grouped = tags.groupby("Id")["Tag"].apply(
        lambda x: ", ".join(x.dropna().astype(str))
    ).reset_index()
    tags_grouped.columns = ["Id", "Tags"]

    quality_answers = answers[answers["Score"] >= config.MIN_ANSWER_SCORE].copy()

    best_answers = quality_answers.sort_values("Score", ascending=False)
    best_answers = best_answers.drop_duplicates(subset="ParentId", keep="first")
    best_answers = best_answers[["ParentId", "Body", "Score"]].rename(columns={
        "ParentId": "Id",
        "Body": "AnswerBody",
        "Score": "AnswerScore"
    })

    merged = questions.merge(best_answers, on="Id", how="inner")
    merged = merged.merge(tags_grouped, on="Id", how="left")
    merged["Tags"] = merged["Tags"].fillna("")

    print(f"Merged Q&A pairs: {len(merged):,}")

    if config.MAX_ROWS:
        merged = merged.head(config.MAX_ROWS)
        print(f"Limited to {config.MAX_ROWS:,} rows")

    return merged


def clean_html(text):
    if pd.isna(text) or not isinstance(text, str):
        return ""
    text = re.sub(r"<code>(.*?)</code>", r" [CODE] \1 [/CODE] ", text, flags=re.DOTALL)
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    text = text.replace("&amp;", "&").replace("&lt;", "<").replace("&gt;", ">")
    text = text.replace("&quot;", '"').replace("&#39;", "'")
    return text


def create_documents(merged_df):
    documents = []

    for _, row in merged_df.iterrows():
        title = str(row.get("Title", "")).strip()
        q_body = clean_html(row.get("Body", ""))
        a_body = clean_html(row.get("AnswerBody", ""))
        tags = str(row.get("Tags", "")).strip()
        q_score = int(row.get("Score", 0))
        a_score = int(row.get("AnswerScore", 0))

        if not title or not a_body:
            continue

        search_text = f"{title}. {q_body[:300]}"
        if tags:
            search_text += f" Tags: {tags}"

        full_text = (
            f"Question: {title}\n"
            f"{q_body[:400]}\n"
            f"Tags: {tags}\n"
            f"Best Answer (Score: {a_score}):\n"
            f"{a_body[:800]}"
        )

        documents.append({
            "search_text": search_text,
            "full_text": full_text,
            "title": title,
            "tags": tags,
            "q_score": q_score,
            "a_score": a_score,
            "q_id": int(row["Id"])
        })

    print(f"Created {len(documents):,} searchable documents")
    return documents


def build_index(documents):
    print(f"Loading embedding model: {config.EMBED_MODEL_NAME}")
    embed_model = SentenceTransformer(config.EMBED_MODEL_NAME, local_files_only=True)

    search_texts = [doc["search_text"] for doc in documents]

    print(f"Embedding {len(search_texts):,} documents...")
    start = time.time()
    embeddings = embed_model.encode(
        search_texts,
        show_progress_bar=True,
        batch_size=config.EMBED_BATCH_SIZE,
        normalize_embeddings=True,
    )
    print(f"Embedding done in {time.time() - start:.1f}s")

    embeddings = np.array(embeddings).astype("float32")
    dimension = embeddings.shape[1]
    index = faiss.IndexFlatIP(dimension)
    index.add(embeddings)

    print(f"FAISS index: {index.ntotal:,} vectors, dim={dimension}")
    return index, embeddings


def save_to_disk(index, embeddings, documents):
    store_path = Path(config.INDEX_DIR)
    store_path.mkdir(exist_ok=True)

    faiss.write_index(index, str(store_path / "index.faiss"))

    np.save(str(store_path / "embeddings.npy"), embeddings)

    docs_to_save = []
    for doc in documents:
        docs_to_save.append({
            "full_text": doc["full_text"],
            "title": doc["title"],
            "tags": doc["tags"],
            "q_score": doc["q_score"],
            "a_score": doc["a_score"],
            "q_id": doc["q_id"]
        })

    with open(store_path / "documents.json", "w", encoding="utf-8") as f:
        json.dump(docs_to_save, f, ensure_ascii=False)

    metadata = {
        "total_documents": len(documents),
        "embedding_model": config.EMBED_MODEL_NAME,
        "dimension": embeddings.shape[1],
        "min_answer_score": config.MIN_ANSWER_SCORE,
    }
    with open(store_path / "metadata.json", "w") as f:
        json.dump(metadata, f, indent=2)

    print(f"All files saved to {config.INDEX_DIR}/")


def main():
    print("=" * 50)
    print("INGESTION PIPELINE")
    print("=" * 50)

    total_start = time.time()
    merged = load_and_merge()
    documents = create_documents(merged)

    if not documents:
        print("No valid documents created")
        return

    index, embeddings = build_index(documents)
    save_to_disk(index, embeddings, documents)

    print(f"\nDone in {time.time() - total_start:.1f}s")
    print(f"Documents: {len(documents):,}")
    print("Next: python main.py")


if __name__ == "__main__":
    main()