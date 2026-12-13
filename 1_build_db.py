import os
import re
import json
import pickle
import pymupdf
import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

RAW_PDF_DIR = "data/raw_pdfs"
OUTPUT_JSON = "data/bns_master.json"
OUTPUT_FAISS = "data/bns_faiss.index"
OUTPUT_CHUNKS = "data/bns_chunks.pkl"

def extract_chunks_from_pdfs():
    chunks = []
    pdf_files = [
        ("BNS2023.pdf", "Bharatiya Nyaya Sanhita (BNS) 2023"),
        ("COMPARISON SUMMARY BNS to IPC.pdf", "BNS to IPC Comparison Table"),
        ("BNSS2023.pdf", "Bharatiya Nagarik Suraksha Sanhita (BNSS) 2023"),
        ("Comparison summary BNSS to CrPC.pdf", "BNSS to CrPC Comparison Table")
    ]

    for filename, doc_label in pdf_files:
        path = os.path.join(RAW_PDF_DIR, filename)
        if not os.path.exists(path):
            print(f"Skipping missing file: {filename}")
            continue

        doc = pymupdf.open(path)
        print(f"Processing {filename} ({len(doc)} pages)...")

        for page_num, page in enumerate(doc, 1):
            text = re.sub(r'\s+', ' ', page.get_text("text")).strip()
            if len(text) < 50:
                continue

            # Split each page into ~1200-char overlapping windows so every section is captured cleanly
            step = 1000
            window = 1300
            for start in range(0, len(text), step):
                chunk_slice = text[start:start + window]
                if len(chunk_slice) < 80:
                    continue
                chunks.append({
                    "metadata": {
                        "source": doc_label,
                        "page": page_num
                    },
                    "text": f"[{doc_label} | Page {page_num}] {chunk_slice}"
                })
    return chunks

def build_database():
    print("1. Extracting structured chunks from all legal PDFs...")
    chunks = extract_chunks_from_pdfs()
    print(f"Total legal chunks created: {len(chunks)}")

    with open(OUTPUT_JSON, "w", encoding="utf-8") as f:
        json.dump(chunks[:100], f, ensure_ascii=False, indent=2)

    print("2. Generating Multilingual Embeddings on CPU...")
    model = SentenceTransformer("paraphrase-multilingual-MiniLM-L12-v2")
    texts = [c["text"] for c in chunks]
    embeddings = model.encode(texts, show_progress_bar=True, convert_to_numpy=True)

    faiss.normalize_L2(embeddings)
    dimension = embeddings.shape[1]
    index = faiss.IndexFlatIP(dimension)
    index.add(embeddings)

    faiss.write_index(index, OUTPUT_FAISS)
    with open(OUTPUT_CHUNKS, "wb") as f:
        pickle.dump(chunks, f)

    print("Database rebuild complete! All BNS, BNSS, and IPC comparison sections indexed.")

if __name__ == "__main__":
    build_database()
