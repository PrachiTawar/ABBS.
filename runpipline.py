"""
run_pipeline.py
===============
Orchestrates Steps 1–5 in sequence.
Run this single script to execute the entire ML recommendation pipeline.

Usage:
    python run_pipeline.py

    # Dry-run (skips Firestore writes):
    python run_pipeline.py --dry-run

    # Skip Firestore fetch (use existing CSVs):
    python run_pipeline.py --skip-fetch
"""

import sys
import time
import argparse

def banner(step: str):
    print("\n" + "=" * 60)
    print(f"  {step}")
    print("=" * 60 + "\n")

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dry-run",    action="store_true", help="Skip Firestore writes in step5")
    parser.add_argument("--skip-fetch", action="store_true", help="Skip step1 and use existing CSVs")
    args = parser.parse_args()

    t0 = time.time()

    # Step 1 ──────────────────────────────────────────────────────────────────
    if not args.skip_fetch:
        banner("STEP 1 — Fetching Firestore data")
        from step1_fetch_firestore import main as step1
        step1()
    else:
        print("[Skip] Step 1 — using existing CSVs in data/")

    # Step 2 ──────────────────────────────────────────────────────────────────
    banner("STEP 2 — Generating embeddings")
    from step2_generate_embeddings import main as step2
    step2()

    # Step 3 ──────────────────────────────────────────────────────────────────
    banner("STEP 3 — Computing cosine similarity")
    from step3_similarity import main as step3
    step3()

    # Step 4 ──────────────────────────────────────────────────────────────────
    banner("STEP 4 — Blending similarity + ratings")
    from step4_scoring import main as step4
    step4()

    # Step 5 ──────────────────────────────────────────────────────────────────
    banner("STEP 5 — Uploading recommendations to Firestore")
    if args.dry_run:
        import step5_upload_recommendations as s5
        s5.DRY_RUN = True
        s5.main()
    else:
        from step5_upload_recommendations import main as step5
        step5()

    elapsed = time.time() - t0
    print(f"\n✅  Full pipeline completed in {elapsed:.1f}s\n")


if __name__ == "__main__":
    main()