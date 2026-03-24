"""
Candidate-Job Matching Pipeline
Uses mmBERT API to embed CVs and job posts, then computes cosine similarity.
Run: python matching_pipeline.py
"""

import json
import os
import time
import warnings

import numpy as np
import pandas as pd
import requests

warnings.filterwarnings('ignore')

# ── CONFIG ────────────────────────────────────────────────────
EMBED_URL          = "https://bard53-mmbert.hf.space/embed"
TRAINING_FILE      = "Matching_training.xlsx"
VALIDATION_FILE    = "Matching_validation.xlsx"
OUTPUT_FILE        = "Matching_validation_with_matches.xlsx"
MATCHES_CSV        = "Matching_validation_matches.csv"
CV_CACHE_FILE      = "cv_embeddings_cache.json"
JOB_CACHE_FILE     = "job_embeddings_cache.json"


# ── HELPERS ───────────────────────────────────────────────────
def get_embedding(text, retries=3):
    for attempt in range(retries):
        try:
            r = requests.post(
                EMBED_URL,
                json={"text": text},
                timeout=60,
                verify=False
            )
            if r.status_code == 200:
                return r.json()['embedding']
            else:
                print(f"  API error {r.status_code}, retrying...")
        except Exception as e:
            print(f"  Request failed: {e}, retrying ({attempt+1}/{retries})...")
            time.sleep(2)
    return None


def cosine_similarity_matrix(mat_a, mat_b):
    """Compute cosine similarity between all rows of mat_a and mat_b."""
    norm_a = mat_a / np.linalg.norm(mat_a, axis=1, keepdims=True)
    norm_b = mat_b / np.linalg.norm(mat_b, axis=1, keepdims=True)
    return norm_a @ norm_b.T


def clean_text(text, max_chars=1500):
    if pd.isna(text):
        return ""
    text = str(text)
    for noise in ['Anonymized CV:', 'Text:', '"""', "'''", 'CV:', '\n', '\r', '\t']:
        text = text.replace(noise, ' ')
    return ' '.join(text.split())[:max_chars]


def load_cache(filepath):
    if os.path.exists(filepath):
        with open(filepath, 'r') as f:
            return json.load(f)
    return {}


def save_cache(cache, filepath):
    with open(filepath, 'w') as f:
        json.dump(cache, f)


# ── MAIN ──────────────────────────────────────────────────────
def main():
    # 1. Test API
    print("=" * 60)
    print("Testing API connection...")
    test = get_embedding("software engineer python")
    if test is None:
        print("❌ API not reachable! Check your internet connection.")
        return
    print(f"✅ API working! Embedding dimension: {len(test)}")
    print("=" * 60)

    # 2. Load validation data
    print("\nLoading validation data...")
    val = pd.read_excel(VALIDATION_FILE, sheet_name=None)
    val_candidates = val['Candidates']
    val_jobs       = val['Job_posts']
    print(f"✅ {len(val_candidates)} candidates | {len(val_jobs)} jobs")

    # 3. Clean text
    print("\nCleaning text...")
    val_candidates['clean_cv']  = val_candidates['CV_text'].apply(clean_text)
    val_jobs['clean_job']       = val_jobs['Job_post_eng'].apply(clean_text)
    print("✅ Text cleaned")

    # 4. Embed CVs (with cache so you can resume)
    print("\n" + "=" * 60)
    print("STEP 1/3 — Embedding CVs")
    print("=" * 60)
    cv_cache = load_cache(CV_CACHE_FILE)
    print(f"Already done: {len(cv_cache)}/{len(val_candidates)}")

    for i, (_, row) in enumerate(val_candidates.iterrows()):
        cid = str(row['CANDIDATE_ID'])
        if cid in cv_cache:
            continue
        emb = get_embedding(row['clean_cv'])
        if emb is not None:
            cv_cache[cid] = emb
        done = sum(1 for k in [str(r['CANDIDATE_ID']) for _, r in val_candidates.iterrows()] if k in cv_cache)
        print(f"  CV {done}/{len(val_candidates)} | ID: {cid}", end='\r')
        if len(cv_cache) % 50 == 0:
            save_cache(cv_cache, CV_CACHE_FILE)

    save_cache(cv_cache, CV_CACHE_FILE)
    print(f"\n✅ CVs embedded: {len(cv_cache)}/{len(val_candidates)}")

    # 5. Embed Jobs (with cache)
    print("\n" + "=" * 60)
    print("STEP 2/3 — Embedding Job Posts")
    print("=" * 60)
    job_cache = load_cache(JOB_CACHE_FILE)
    print(f"Already done: {len(job_cache)}/{len(val_jobs)}")

    for i, (_, row) in enumerate(val_jobs.iterrows()):
        oid = str(row['Offer_ID'])
        if oid in job_cache:
            continue
        emb = get_embedding(row['clean_job'])
        if emb is not None:
            job_cache[oid] = emb
        done = sum(1 for k in [str(r['Offer_ID']) for _, r in val_jobs.iterrows()] if k in job_cache)
        print(f"  Job {done}/{len(val_jobs)} | ID: {oid}", end='\r')
        if len(job_cache) % 50 == 0:
            save_cache(job_cache, JOB_CACHE_FILE)

    save_cache(job_cache, JOB_CACHE_FILE)
    print(f"\n✅ Jobs embedded: {len(job_cache)}/{len(val_jobs)}")

    # 6. Compute similarity
    print("\n" + "=" * 60)
    print("STEP 3/3 — Computing Affinity Scores")
    print("=" * 60)

    cv_ids  = [str(r['CANDIDATE_ID']) for _, r in val_candidates.iterrows() if str(r['CANDIDATE_ID']) in cv_cache]
    job_ids = [str(r['Offer_ID'])     for _, r in val_jobs.iterrows()       if str(r['Offer_ID'])     in job_cache]

    cv_mat  = np.array([cv_cache[k]  for k in cv_ids])
    job_mat = np.array([job_cache[k] for k in job_ids])

    print(f"Computing {len(cv_ids)} x {len(job_ids)} similarity matrix...")
    sim_matrix = cosine_similarity_matrix(cv_mat, job_mat)
    print(f"✅ Matrix shape: {sim_matrix.shape}")

    # 7. Build results and stream directly to CSV (avoids Excel memory limits)
    print(f"\nWriting all pairs to {MATCHES_CSV}...")
    header_written = False
    total_pairs = 0

    with open(MATCHES_CSV, 'w', newline='', encoding='utf-8') as f:
        for i, cid in enumerate(cv_ids):
            scores = sim_matrix[i]
            chunk_rows = []
            for j, oid in enumerate(job_ids):
                chunk_rows.append({
                    'CANDIDATE_ID':   cid,
                    'Offer_ID':       oid,
                    'affinity_score': round(float(scores[j]), 6)
                })
            chunk_df = pd.DataFrame(chunk_rows)
            chunk_df.to_csv(f, index=False, header=not header_written)
            header_written = True
            total_pairs += len(chunk_rows)

            if i % 100 == 0:
                print(f"  Processing candidate {i+1}/{len(cv_ids)}...")

    print(f"✅ Total pairs written: {total_pairs:,}")

    # 8. Save Candidates + Job_posts to Excel (these are small, no issue)
    print(f"\nSaving {OUTPUT_FILE} (Candidates + Job_posts sheets)...")
    with pd.ExcelWriter(OUTPUT_FILE, engine='openpyxl') as writer:
        val_candidates.drop(columns=['clean_cv']).to_excel(writer, sheet_name='Candidates', index=False)
        val_jobs.drop(columns=['clean_job']).to_excel(writer, sheet_name='Job_posts', index=False)
    print(f"✅ Saved: {OUTPUT_FILE}")

    print("\n🎉 ALL DONE!")
    print(f"  📊 Submit: {OUTPUT_FILE}  (Candidates + Job_posts sheets)")
    print(f"  📄 Submit: {MATCHES_CSV}  (all {total_pairs:,} candidate-job pairs)")
    print("=" * 60)


if __name__ == "__main__":
    main()