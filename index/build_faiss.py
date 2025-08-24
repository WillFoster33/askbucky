#!/usr/bin/env python3
import json
from pathlib import Path
from typing import Dict, List, Tuple

import faiss
import numpy as np
import pandas as pd
from tqdm import tqdm

from embed import get_embedder, VECTOR_DIMENSION

def load_chunks(chunks_path: str) -> Tuple[List[str], List[Dict]]:
    """Load chunks from JSONL file, returning texts and metadata separately."""
    texts = []
    metadata = []
    
    print(f"Loading chunks from {chunks_path}...")
    with open(chunks_path) as f:
        for line in tqdm(f):
            chunk = json.loads(line)
            # Extract text for embedding
            texts.append(chunk.pop('text'))
            # Store remaining fields as metadata
            metadata.append(chunk)
    
    return texts, metadata

def build_index(texts: List[str], show_progress: bool = True) -> Tuple[faiss.IndexFlatIP, np.ndarray]:
    """Build FAISS index from texts."""
    # Get embeddings
    embedder = get_embedder()
    vectors = embedder.embed_batch(texts, show_progress=show_progress)
    
    # Create FAISS index (inner product, normalized vectors)
    index = faiss.IndexFlatIP(VECTOR_DIMENSION)
    index.add(vectors)
    
    return index, vectors

def main():
    # Setup paths
    data_dir = Path('data')
    chunks_path = data_dir / 'chunks.jsonl'
    faiss_path = data_dir / 'faiss.index'
    meta_path = data_dir / 'meta.parquet'
    
    # Load and process chunks
    texts, metadata = load_chunks(str(chunks_path))
    print(f"Loaded {len(texts)} chunks")
    
    # Build FAISS index
    print("Building FAISS index...")
    index, vectors = build_index(texts)
    
    # Save FAISS index
    print(f"Saving index to {faiss_path}...")
    faiss.write_index(index, str(faiss_path))
    
    # Prepare and save metadata
    print(f"Saving metadata to {meta_path}...")
    df = pd.DataFrame(metadata)
    
    # Add vector metadata
    df['vector_dim'] = VECTOR_DIMENSION
    df['normed'] = True  # We normalize vectors in embed.py
    
    # Save as parquet
    df.to_parquet(meta_path, index=False)
    
    print(f"Done! Created index with {len(texts)} vectors")
    print(f"Index file size: {faiss_path.stat().st_size / 1024 / 1024:.1f}MB")
    print(f"Metadata file size: {meta_path.stat().st_size / 1024 / 1024:.1f}MB")

if __name__ == '__main__':
    main() 