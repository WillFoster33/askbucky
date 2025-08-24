#!/usr/bin/env python3
import argparse
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import faiss
import numpy as np
import pandas as pd

from embed import get_embedder, VECTOR_DIMENSION

class Searcher:
    def __init__(self, index_path: str, meta_path: str):
        """Initialize searcher with paths to FAISS index and metadata."""
        # Load FAISS index
        self.index = faiss.read_index(index_path)
        
        # Load metadata
        self.meta_df = pd.read_parquet(meta_path)
        
        # Verify index matches metadata
        assert self.index.ntotal == len(self.meta_df), \
            f"Index size ({self.index.ntotal}) doesn't match metadata size ({len(self.meta_df)})"
        
        # Create embedder
        self.embedder = get_embedder()
    
    def search(self, query: str, k: int = 5) -> List[Dict]:
        """Search for similar chunks."""
        # Embed query
        query_vector = self.embedder.embed_single(query)
        
        # Search index
        scores, indices = self.index.search(query_vector.reshape(1, -1), k)
        
        # Get metadata for results
        results = []
        for score, idx in zip(scores[0], indices[0]):
            if idx != -1:  # FAISS returns -1 for not enough results
                meta = self.meta_df.iloc[idx].to_dict()
                results.append({
                    'course_code': meta['course_code'],
                    'course_title': meta['course_title'],
                    'text': meta['text'] if 'text' in meta else None,
                    'score': float(score)
                })
        
        return results

def main():
    parser = argparse.ArgumentParser(description='Search course chunks')
    parser.add_argument('--q', required=True, help='Search query')
    parser.add_argument('--k', type=int, default=5, help='Number of results to return')
    args = parser.parse_args()
    
    # Setup paths
    data_dir = Path('data')
    index_path = data_dir / 'faiss.index'
    meta_path = data_dir / 'meta.parquet'
    
    # Create searcher
    searcher = Searcher(str(index_path), str(meta_path))
    
    # Search
    results = searcher.search(args.q, args.k)
    
    # Print results
    print(f"\nTop {len(results)} results for: {args.q}\n")
    for i, hit in enumerate(results, 1):
        print(f"{i}. {hit['course_code']} - {hit['course_title']}")
        print(f"   Score: {hit['score']:.3f}")
        if hit['text']:
            print(f"   {hit['text'][:200]}...")
        print()

if __name__ == '__main__':
    main() 