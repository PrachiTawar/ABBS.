"""
step3_similarity.py
===================
Step 3: Load saved embeddings and compute cosine similarity between every
pair of resources. Return the top-N most similar resources for each item
and save results locally.

Since embeddings were L2-normalised in Step 2, cosine similarity
equals the dot product, which numpy handles very efficiently.

Requirements:
    pip install numpy pandas scikit-learn

Run AFTER step2_generate_embeddings.py.
"""

import os
import json
import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity

# ─── Configuration ────────────────────────────────────────────────────────────
EMBEDDINGS_DIR   = "embeddings"
DATA_DIR         = "data"
EMBEDDINGS_FILE  = os.path.join(EMBEDDINGS_DIR, "resource_embeddings.npy")
METADATA_FILE    = os.path.join(EMBEDDINGS_DIR, "resource_metadata.json")
SIMILARITY_FILE  = os.path.join(EMBEDDINGS_DIR, "similarity_matrix.npy")
SIM_RESULTS_FILE = os.path.join(DATA_DIR, "similarity_results.json")
TOP_N            = 5      # how many similar resources to return per item
MIN_SCORE        = 0.10   # discard pairs with similarity below this threshold
# ──────────────────────────────────────────────────────────────────────────────


def load_artifacts():
    """Load embeddings + metadata saved in Step 2."""
    for path in [EMBEDDINGS_FILE, METADATA_FILE]:
        if not os.path.exists(path):
            raise FileNotFoundError(
                f"'{path}' not found. Run step2_generate_embeddings.py first."
            )

    embeddings = np.load(EMBEDDINGS_FILE)
    with open(METADATA_FILE, "r", encoding="utf-8") as f:
        metadata = json.load(f)

    ids = [r["id"] for r in metadata["resources"]]
    print(f"[Load] {len(ids)} resources, embedding shape {embeddings.shape}")
    return embeddings, ids, metadata


def compute_similarity_matrix(embeddings: np.ndarray) -> np.ndarray:
    """
    Compute the full (N × N) cosine similarity matrix.
    Embeddings are already L2-normalised → cosine_sim = dot product.
    Diagonal (self-similarity) is always 1.0 and will be excluded later.
    """
    print(f"[Similarity] Computing {len(embeddings)}×{len(embeddings)} cosine similarity matrix ...")
    sim_matrix = cosine_similarity(embeddings)      # shape: (N, N), values in [-1, 1]
    print(f"[Similarity] Done. Matrix shape: {sim_matrix.shape}")
    print(f"[Similarity] Score range: min={sim_matrix.min():.4f}  max (excl. diagonal)={np.sort(sim_matrix, axis=1)[:, -2].max():.4f}")
    return sim_matrix


def top_n_similar(sim_matrix: np.ndarray, ids: list, top_n: int = 5, min_score: float = 0.1) -> dict:
    """
    For each resource, find the top_n most similar other resources.

    Returns:
        dict mapping resource_id → list of dicts:
            { "id": str, "score": float }   sorted descending by score
    """
    results = {}
    n = len(ids)

    for i in range(n):
        row = sim_matrix[i].copy()
        row[i] = -1.0        # exclude self (diagonal)

        # Get indices sorted by score descending
        sorted_indices = np.argsort(row)[::-1]

        similar = []
        for j in sorted_indices:
            score = float(row[j])
            if score < min_score:
                break
            similar.append({"id": ids[j], "score": round(score, 6)})
            if len(similar) >= top_n:
                break

        results[ids[i]] = similar
        print(
            f"  [{ids[i][:8]}...] top-{len(similar)}: "
            + ", ".join(f"{s['id'][:6]}({s['score']:.3f})" for s in similar[:3])
            + ("..." if len(similar) > 3 else "")
        )

    return results


def main():
    os.makedirs(DATA_DIR, exist_ok=True)

    # ── Load ─────────────────────────────────────────────────────────────────
    embeddings, ids, metadata = load_artifacts()

    if len(ids) < 2:
        print("[Warning] Fewer than 2 resources — similarity is not meaningful.")
        return {}, ids

    # ── Compute similarity matrix ─────────────────────────────────────────────
    sim_matrix = compute_similarity_matrix(embeddings)

    # Persist matrix for later re-use (Step 4 scoring)
    np.save(SIMILARITY_FILE, sim_matrix)
    print(f"[Save] Similarity matrix → {SIMILARITY_FILE}  ({sim_matrix.nbytes / 1024:.1f} KB)\n")

    # ── Find top-N similar per resource ───────────────────────────────────────
    print(f"\n[TopN] Extracting top-{TOP_N} similar resources (min_score={MIN_SCORE}) ...")
    results = top_n_similar(sim_matrix, ids, top_n=TOP_N, min_score=MIN_SCORE)

    # ── Save results ──────────────────────────────────────────────────────────
    with open(SIM_RESULTS_FILE, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print(f"\n[Save] Similarity results → {SIM_RESULTS_FILE}")

    # ── Summary ───────────────────────────────────────────────────────────────
    avg_similar = np.mean([len(v) for v in results.values()])
    print(f"\n[Summary] {len(results)} resources processed")
    print(f"          Average similar resources found per item: {avg_similar:.1f}")
    print("\n[Done] Step 3 complete. Proceed to step4_scoring.py\n")

    return results, ids


if __name__ == "__main__":
    main()