"""
step5_upload_recommendations.py
================================
Step 5: Upload scored recommendation results to Firestore.

Collection: recommendations
Document ID: <resourceId>   (one doc per resource, upserted)
Schema:
    {
      "resourceId":   "<Firestore upload doc ID>",
      "recommended":  ["<id1>", "<id2>", ...],   # ordered by final_score
      "scores":       [                           # optional — for debugging
          { "id": "<id>", "final_score": 0.8321, "similarity": 0.72, "norm_rating": 0.60 },
          ...
      ],
      "updatedAt":    <Firestore server timestamp>
    }

Requirements:
    pip install firebase-admin

Run AFTER step4_scoring.py.
"""

import os
import json
import time
import firebase_admin
from firebase_admin import credentials, firestore

# ─── Configuration ────────────────────────────────────────────────────────────
SERVICE_ACCOUNT_PATH = "serviceAccountKey.json"
DATA_DIR             = "data"
SCORED_FILE          = os.path.join(DATA_DIR, "scored_recommendations.json")
FIRESTORE_COLLECTION = "recommendations"
BATCH_SIZE           = 400      # Firestore max per batch-write is 500; keep headroom
TOP_N_UPLOAD         = 5        # how many recommended IDs to store per document
DRY_RUN              = False    # set True to preview without writing to Firestore
# ──────────────────────────────────────────────────────────────────────────────


def init_firebase():
    if not firebase_admin._apps:
        cred = credentials.Certificate(SERVICE_ACCOUNT_PATH)
        firebase_admin.initialize_app(cred)
        print(f"[Firebase] Initialised with: {SERVICE_ACCOUNT_PATH}")
    return firestore.client()


def upload_in_batches(db, scored: dict, collection: str, top_n: int, batch_size: int):
    """
    Use Firestore batched writes for efficiency.
    Each batch commits up to batch_size document writes atomically.
    """
    total     = len(scored)
    committed = 0
    errors    = 0
    server_ts = firestore.SERVER_TIMESTAMP

    items      = list(scored.items())
    batch_num  = 0

    for start in range(0, total, batch_size):
        chunk      = items[start : start + batch_size]
        batch      = db.batch()
        batch_num += 1

        for source_id, recs in chunk:
            top_recs = recs[:top_n]

            doc_data = {
                "resourceId":  source_id,
                "recommended": [r["id"] for r in top_recs],
                "scores": [
                    {
                        "id":          r["id"],
                        "final_score": r.get("final_score",  0.0),
                        "similarity":  r.get("similarity",   0.0),
                        "norm_rating": r.get("norm_rating",  0.0),
                    }
                    for r in top_recs
                ],
                "updatedAt": server_ts,
            }

            ref = db.collection(collection).document(source_id)
            batch.set(ref, doc_data, merge=False)   # overwrite entirely

        if DRY_RUN:
            print(f"[DryRun] Batch {batch_num}: would write {len(chunk)} docs → NOT committed")
            committed += len(chunk)
        else:
            try:
                batch.commit()
                committed += len(chunk)
                print(f"[Batch {batch_num}] ✓ Committed {len(chunk)} docs  (total: {committed}/{total})")
            except Exception as e:
                errors += len(chunk)
                print(f"[Batch {batch_num}] ✗ Error: {e}")

        # Brief pause to avoid overwhelming Firestore quotas
        if start + batch_size < total:
            time.sleep(0.3)

    return committed, errors


def main():
    if not os.path.exists(SCORED_FILE):
        raise FileNotFoundError(
            f"'{SCORED_FILE}' not found. Run step4_scoring.py first."
        )

    with open(SCORED_FILE, "r", encoding="utf-8") as f:
        scored = json.load(f)

    print(f"[Load] {len(scored)} resources to upload → '{FIRESTORE_COLLECTION}'")
    print(f"       Top-N per resource: {TOP_N_UPLOAD}   |   Batch size: {BATCH_SIZE}")
    print(f"       DRY_RUN: {DRY_RUN}\n")

    # ── Preview ───────────────────────────────────────────────────────────────
    print("[Preview] Sample recommendation documents:")
    for source_id, recs in list(scored.items())[:2]:
        top = recs[:TOP_N_UPLOAD]
        print(f"  Doc ID  : {source_id}")
        recommended_ids = [r['id'] for r in top]
        print(f"  recommended: {recommended_ids}")
        scores = [f"{r.get('final_score',0):.4f}" for r in top]
        print(f"  scores     : {scores}\n")

    # ── Upload ────────────────────────────────────────────────────────────────
    if not DRY_RUN:
        db = init_firebase()
    else:
        db = None

    committed, errors = upload_in_batches(
        db, scored,
        collection=FIRESTORE_COLLECTION,
        top_n=TOP_N_UPLOAD,
        batch_size=BATCH_SIZE
    )

    # ── Summary ───────────────────────────────────────────────────────────────
    print("\n" + "=" * 55)
    print(f"  Upload complete")
    print(f"  Documents written : {committed}")
    print(f"  Errors            : {errors}")
    print(f"  Collection        : {FIRESTORE_COLLECTION}")
    if DRY_RUN:
        print("  *** DRY RUN — nothing actually written ***")
    print("=" * 55)
    print("[Done] Step 5 complete. Now update index.html (Step 6).\n")


if __name__ == "__main__":
    main()