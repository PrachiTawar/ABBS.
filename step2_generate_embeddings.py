"""
step2_generate_embeddings.py
============================
Step 2: Load resources + reviews from CSV, build a rich text representation
per resource (title + subject + tags + all review text), generate sentence
embeddings using all-MiniLM-L6-v2, and save embeddings + metadata locally.

Requirements:
    pip install sentence-transformers pandas numpy

Run AFTER step1_fetch_firestore.py (needs data/resources.csv, data/reviews.csv).
"""

import os
import ast
import json
import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer

# ─── Configuration ────────────────────────────────────────────────────────────
DATA_DIR        = "data"
EMBEDDINGS_DIR  = "embeddings"
MODEL_NAME      = "sentence-transformers/all-MiniLM-L6-v2"
RESOURCES_CSV   = os.path.join(DATA_DIR, "resources.csv")
REVIEWS_CSV     = os.path.join(DATA_DIR, "reviews.csv")
EMBEDDINGS_FILE = os.path.join(EMBEDDINGS_DIR, "resource_embeddings.npy")
METADATA_FILE   = os.path.join(EMBEDDINGS_DIR, "resource_metadata.json")
# ──────────────────────────────────────────────────────────────────────────────


def safe_parse_list(val) -> list:
    """Parse a list-like value that may be stored as a string repr in CSV."""
    if isinstance(val, list):
        return val
    if isinstance(val, str) and val.startswith("["):
        try:
            return ast.literal_eval(val)
        except Exception:
            pass
    return []


def build_text_representation(row: pd.Series, reviews_by_resource: dict) -> str:
    """
    Combine all meaningful text fields into a single string for embedding.
    Richer text → better semantic similarity.

    Field weights (by repetition):
        title    × 3   (most important signal)
        subject  × 2
        semester × 1
        tags     × 2   (user-curated keywords)
        reviews  × 1   (crowd-sourced descriptors)
    """
    parts = []

    title   = str(row.get("title",   "") or "").strip()
    subject = str(row.get("subject", "") or "").strip()
    sem     = str(row.get("semester","") or "").strip()
    rtype   = str(row.get("resourceType","") or "").strip()
    college = str(row.get("college", "") or "").strip()
    tags    = safe_parse_list(row.get("tags", []))

    # Weighted repetition
    if title:   parts.extend([title] * 3)
    if subject: parts.extend([subject] * 2)
    if sem:     parts.append(sem)
    if rtype:   parts.append(rtype)
    if college: parts.append(college)
    if tags:    parts.extend(tags * 2)

    # Append all review texts for this resource
    resource_id = str(row.get("id", ""))
    review_texts = reviews_by_resource.get(resource_id, [])
    for rv in review_texts:
        text = str(rv).strip()
        if text:
            parts.append(text)

    combined = ". ".join(filter(None, parts))
    return combined if combined else "resource"


def main():
    os.makedirs(DATA_DIR,       exist_ok=True)
    os.makedirs(EMBEDDINGS_DIR, exist_ok=True)

    # ── Load CSVs ─────────────────────────────────────────────────────────────
    if not os.path.exists(RESOURCES_CSV):
        raise FileNotFoundError(
            f"'{RESOURCES_CSV}' not found. Run step1_fetch_firestore.py first."
        )

    resources_df = pd.read_csv(RESOURCES_CSV, dtype=str).fillna("")
    print(f"[Load] {len(resources_df)} resources loaded from {RESOURCES_CSV}")

    reviews_df = pd.DataFrame(columns=["resourceId", "review", "rating"])
    if os.path.exists(REVIEWS_CSV):
        reviews_df = pd.read_csv(REVIEWS_CSV, dtype=str).fillna("")
        print(f"[Load] {len(reviews_df)} reviews loaded from {REVIEWS_CSV}")
    else:
        print(f"[Load] No reviews CSV found — proceeding without review text")

    # ── Build review lookup: resourceId → list of review strings ─────────────
    reviews_by_resource: dict[str, list] = {}
    for _, row in reviews_df.iterrows():
        rid  = str(row.get("resourceId", "")).strip()
        text = str(row.get("review",     "")).strip()
        if rid and text:
            reviews_by_resource.setdefault(rid, []).append(text)

    print(f"[Reviews] {len(reviews_by_resource)} resources have at least one review\n")

    # ── Build text corpus ─────────────────────────────────────────────────────
    print("[Text] Building combined text representations ...")
    texts = []
    ids   = []
    for _, row in resources_df.iterrows():
        text = build_text_representation(row, reviews_by_resource)
        texts.append(text)
        ids.append(str(row.get("id", "")))
        print(f"  [{row.get('id','?')[:8]}...] → {text[:90]}{'...' if len(text)>90 else ''}")

    print(f"\n[Text] {len(texts)} text representations ready\n")

    # ── Load model + generate embeddings ─────────────────────────────────────
    print(f"[Model] Loading '{MODEL_NAME}' ...")
    model = SentenceTransformer(MODEL_NAME)
    print(f"[Model] Loaded. Embedding dimension: {model.get_sentence_embedding_dimension()}")

    print("[Embed] Generating embeddings (batch_size=32) ...")
    embeddings = model.encode(
        texts,
        batch_size=32,
        show_progress_bar=True,
        normalize_embeddings=True,   # L2-normalise → cosine sim = dot product (fast)
        convert_to_numpy=True
    )
    print(f"[Embed] Done. Shape: {embeddings.shape}  (resources × dimensions)\n")

    # ── Save embeddings ───────────────────────────────────────────────────────
    np.save(EMBEDDINGS_FILE, embeddings)
    print(f"[Save] Embeddings → {EMBEDDINGS_FILE}  ({embeddings.nbytes / 1024:.1f} KB)")

    # ── Save metadata (id → index mapping + text preview) ────────────────────
    metadata = {
        "model":       MODEL_NAME,
        "total":       len(ids),
        "dimension":   int(embeddings.shape[1]),
        "resources":   [
            {
                "index":   i,
                "id":      ids[i],
                "title":   str(resources_df.iloc[i].get("title", "")),
                "subject": str(resources_df.iloc[i].get("subject", "")),
                "text_preview": texts[i][:120]
            }
            for i in range(len(ids))
        ]
    }
    with open(METADATA_FILE, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2, ensure_ascii=False)
    print(f"[Save] Metadata    → {METADATA_FILE}")

    print("\n[Done] Step 2 complete. Proceed to step3_similarity.py\n")
    return embeddings, ids, resources_df


if __name__ == "__main__":
    main()