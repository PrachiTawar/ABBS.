"""
step1_fetch_firestore.py
========================
Step 1: Connect to Firebase Firestore and download 'resources' and 'reviews'
collections into pandas DataFrames, then save them locally as CSV files.

Requirements:
    pip install firebase-admin pandas

Setup:
    1. Go to Firebase Console → Project Settings → Service accounts
    2. Click "Generate new private key" → save as serviceAccountKey.json
    3. Place serviceAccountKey.json in the same folder as this script
       OR set the env variable:  GOOGLE_APPLICATION_CREDENTIALS=path/to/key.json
"""

import os
import json
import pandas as pd
import firebase_admin
from firebase_admin import credentials, firestore

# ─── Configuration ────────────────────────────────────────────────────────────
SERVICE_ACCOUNT_PATH = "C:\Users\user\OneDrive\Desktop\hackart\.venv\neural-breach-hackathon-firebase-adminsdk-fbsvc-fba76e78d4.json"   # ← path to your downloaded key
OUTPUT_DIR           = "data"                      # local folder for CSV files
# ──────────────────────────────────────────────────────────────────────────────


def init_firebase(service_account_path: str) -> firestore.Client:
    """Initialise Firebase app (safe to call multiple times)."""
    if not firebase_admin._apps:
        cred = credentials.Certificate(service_account_path)
        firebase_admin.initialize_app(cred)
        print(f"[Firebase] Initialised with key: {service_account_path}")
    else:
        print("[Firebase] Already initialised — reusing existing app")
    return firestore.client()


def collection_to_dataframe(db: firestore.Client, collection_name: str) -> pd.DataFrame:
    """
    Fetch every document from a Firestore collection and return as a DataFrame.
    The Firestore document ID is added as column 'id'.
    """
    print(f"[Firestore] Fetching collection: '{collection_name}' ...", end=" ")
    docs = db.collection(collection_name).stream()

    rows = []
    for doc in docs:
        row = doc.to_dict()
        row["id"] = doc.id            # preserve document ID
        rows.append(row)

    df = pd.DataFrame(rows)
    print(f"{len(df)} documents loaded.")
    return df


def flatten_timestamp(df: pd.DataFrame, col: str) -> pd.DataFrame:
    """Convert Firestore Timestamp objects to readable strings where present."""
    if col in df.columns:
        df[col] = df[col].apply(
            lambda v: v.strftime("%Y-%m-%d %H:%M:%S") if hasattr(v, "strftime") else v
        )
    return df


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # ── Connect ──────────────────────────────────────────────────────────────
    db = init_firebase(SERVICE_ACCOUNT_PATH)

    # ── Fetch uploads (resources) ─────────────────────────────────────────────
    resources_df = collection_to_dataframe(db, "uploads")

    # Flatten nested uploadedBy dict into separate columns
    if "uploadedBy" in resources_df.columns:
        uploader_df = resources_df["uploadedBy"].apply(
            lambda v: v if isinstance(v, dict) else {}
        ).apply(pd.Series).add_prefix("uploader_")
        resources_df = pd.concat([resources_df.drop(columns=["uploadedBy"]), uploader_df], axis=1)

    # Convert timestamps
    resources_df = flatten_timestamp(resources_df, "timestamp")

    # Ensure tags column is a proper list repr (may come as list or string)
    if "tags" in resources_df.columns:
        resources_df["tags"] = resources_df["tags"].apply(
            lambda v: v if isinstance(v, list) else []
        )

    resources_path = os.path.join(OUTPUT_DIR, "resources.csv")
    resources_df.to_csv(resources_path, index=False)
    print(f"[Save] resources.csv → {resources_path}  ({len(resources_df)} rows, {len(resources_df.columns)} cols)")
    print(f"       Columns: {list(resources_df.columns)}\n")

    # ── Fetch reviews ─────────────────────────────────────────────────────────
    reviews_df = collection_to_dataframe(db, "reviews")
    reviews_df = flatten_timestamp(reviews_df, "createdAt")

    reviews_path = os.path.join(OUTPUT_DIR, "reviews.csv")
    reviews_df.to_csv(reviews_path, index=False)
    print(f"[Save] reviews.csv  → {reviews_path}  ({len(reviews_df)} rows, {len(reviews_df.columns)} cols)")
    print(f"       Columns: {list(reviews_df.columns)}\n")

    # ── Quick summary ─────────────────────────────────────────────────────────
    print("=" * 60)
    print("RESOURCES — sample")
    print(resources_df[["id", "title", "subject", "semester", "privacy"]].head(5).to_string(index=False))
    print("\nREVIEWS — sample")
    if not reviews_df.empty:
        print(reviews_df[["id", "resourceId", "rating", "review"]].head(5).to_string(index=False))
    else:
        print("  (no reviews yet)")
    print("=" * 60)

    return resources_df, reviews_df


if __name__ == "__main__":
    resources_df, reviews_df = main()