"""
step4_scoring.py
================
Step 4: Blend cosine similarity with normalised average rating to compute
a final recommendation score:

    final_score = 0.6 * similarity + 0.4 * normalised_rating

Steps:
  1. Load similarity results (from step3) and reviews CSV (from step1)
  2. Compute average rating per resource; min-max normalise to [0, 1]
  3. For each resource's candidate list, re-rank by final_score
  4. Save scored recommendations ready for Firestore upload

Requirements:
    pip install pandas numpy

Run AFTER step3_similarity.py.
"""

import os
import json
import numpy as np
import pandas as pd

# ─── Configuration ────────────────────────────────────────────────────────────
DATA_DIR          = "data"
EMBEDDINGS_DIR    = "embeddings"
SIM_RESULTS_FILE  = os.path.join(DATA_DIR, "similarity_results.json")
REVIEWS_CSV       = os.path.join(DATA_DIR, "reviews.csv")
RESOURCES_CSV     = os.path.join(DATA_DIR, "resources.csv")
SCORED_FILE       = os.path.join(DATA_DIR, "scored_recommendations.json")
WEIGHT_SIMILARITY = 0.6   # w₁
WEIGHT_RATING     = 0.4   # w₂  (w₁ + w₂ must equal 1.0)
DEFAULT_RATING    = 0.0   # normalised score for resources with no ratings
# ──────────────────────────────────────────────────────────────────────────────


def load_similarity_results() -> dict:
    if not os.path.exists(SIM_RESULTS_FILE):
        raise FileNotFoundError(
            f"'{SIM_RESULTS_FILE}' not found. Run step3_similarity.py first."
        )
    with open(SIM_RESULTS_FILE, "r", encoding="utf-8") as f:
        data = json.load(f)
    print(f"[Load] Similarity results: {len(data)} resources")
    return data


def compute_normalised_ratings(reviews_csv: str, resources_csv: str) -> dict:
    """
    Compute per-resource average rating (1–5) then min-max normalise to [0, 1].
    Resources with no reviews receive DEFAULT_RATING.

    Returns:
        dict mapping resource_id → normalised_rating (float, 0–1)
    """
    # All known resource IDs (so unreviewed ones get default)
    all_ids = set()
    if os.path.exists(resources_csv):
        res_df = pd.read_csv(resources_csv, dtype=str).fillna("")
        all_ids = set(res_df["id"].tolist())

    avg_ratings: dict[str, float] = {rid: 0.0 for rid in all_ids}

    if not os.path.exists(reviews_csv):
        print("[Ratings] No reviews CSV found — all ratings default to 0.0")
        return {rid: DEFAULT_RATING for rid in all_ids}

    reviews_df = pd.read_csv(reviews_csv, dtype=str).fillna("")
    reviews_df["rating"] = pd.to_numeric(reviews_df["rating"], errors="coerce").fillna(0)

    # Average rating per resource
    grouped = reviews_df.groupby("resourceId")["rating"].mean()
    for rid, avg in grouped.items():
        avg_ratings[str(rid)] = float(avg)

    print(f"[Ratings] {len(grouped)} resources have ratings. Range: "
          f"{grouped.min():.2f} – {grouped.max():.2f}  (1–5 scale)")

    # Min-max normalise across resources that have at least one rating
    rated_values = list(grouped.values)
    if len(rated_values) > 1:
        r_min, r_max = min(rated_values), max(rated_values)
        span = r_max - r_min if r_max != r_min else 1.0
        norm_ratings = {
            rid: ((avg_ratings[rid] - r_min) / span) if rid in grouped.index else DEFAULT_RATING
            for rid in avg_ratings
        }
    elif len(rated_values) == 1:
        # Only one rated resource → give it full score
        norm_ratings = {
            rid: (1.0 if rid in grouped.index else DEFAULT_RATING)
            for rid in avg_ratings
        }
    else:
        norm_ratings = {rid: DEFAULT_RATING for rid in avg_ratings}

    print(f"[Ratings] Normalised range: {min(norm_ratings.values()):.3f} – {max(norm_ratings.values()):.3f}")
    return norm_ratings


def blend_scores(
    sim_results: dict,
    norm_ratings: dict,
    w_sim: float = WEIGHT_SIMILARITY,
    w_rat: float = WEIGHT_RATING,
) -> dict:
    """
    Re-rank each candidate list by:
        final_score = w_sim * similarity + w_rat * normalised_rating_of_candidate

    The rating component reflects the *candidate's* quality, not the query resource's.
    This nudges highly-rated resources to appear higher in recommendations.
    """
    scored: dict[str, list] = {}

    for source_id, candidates in sim_results.items():
        rescored = []
        for c in candidates:
            cid       = c["id"]
            sim_score = float(c["score"])
            rat_score = norm_ratings.get(cid, DEFAULT_RATING)
            final     = round(w_sim * sim_score + w_rat * rat_score, 6)

            rescored.append({
                "id":           cid,
                "similarity":   round(sim_score, 6),
                "norm_rating":  round(rat_score, 6),
                "final_score":  final
            })

        # Sort by final_score descending
        rescored.sort(key=lambda x: x["final_score"], reverse=True)
        scored[source_id] = rescored

    return scored


def main():
    os.makedirs(DATA_DIR, exist_ok=True)

    # ── Load inputs ───────────────────────────────────────────────────────────
    sim_results  = load_similarity_results()
    norm_ratings = compute_normalised_ratings(REVIEWS_CSV, RESOURCES_CSV)

    # ── Blend scores ──────────────────────────────────────────────────────────
    print(f"\n[Scoring] Blending: {WEIGHT_SIMILARITY}×similarity + {WEIGHT_RATING}×normalised_rating ...")
    scored = blend_scores(sim_results, norm_ratings)

    # ── Print sample ──────────────────────────────────────────────────────────
    print("\n[Sample] First 3 resources — top recommendations after scoring:")
    for source_id, recs in list(scored.items())[:3]:
        print(f"\n  Source: {source_id[:12]}...")
        for r in recs[:3]:
            print(f"    → {r['id'][:12]}  sim={r['similarity']:.3f}  "
                  f"rating={r['norm_rating']:.3f}  final={r['final_score']:.4f}")

    # ── Save ──────────────────────────────────────────────────────────────────
    with open(SCORED_FILE, "w", encoding="utf-8") as f:
        json.dump(scored, f, indent=2, ensure_ascii=False)
    print(f"\n[Save] Scored recommendations → {SCORED_FILE}")
    print("[Done] Step 4 complete. Proceed to step5_upload_recommendations.py\n")

    return scored


if __name__ == "__main__":
    main()