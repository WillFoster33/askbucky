#!/usr/bin/env python3
import os
from typing import List, Optional

import numpy as np
from dotenv import load_dotenv
from openai import OpenAI
from tqdm import tqdm

# Load environment variables
load_dotenv()

# Constants
EMBED_MODEL = "text-embedding-3-small"
VECTOR_DIMENSION = 1536  # Dimension of text-embedding-3-small
BATCH_SIZE = 100  # Number of texts to embed in parallel

class Embedder:
    def __init__(self, api_key: Optional[str] = None):
        """Initialize embedder with optional API key."""
        self.api_key = api_key or os.getenv("OPENAI_API_KEY")
        if not self.api_key:
            raise ValueError("OpenAI API key not found. Set OPENAI_API_KEY environment variable.")
        
        self.client = OpenAI(api_key=self.api_key)
    
    def embed_batch(self, texts: List[str], show_progress: bool = True) -> np.ndarray:
        """Embed a batch of texts, returning normalized vectors."""
        if not texts:
            return np.array([])
        
        all_embeddings = []
        iterator = range(0, len(texts), BATCH_SIZE)
        if show_progress:
            iterator = tqdm(iterator, desc="Embedding texts", unit="batch")
        
        for i in iterator:
            batch = texts[i:i + BATCH_SIZE]
            try:
                response = self.client.embeddings.create(
                    model=EMBED_MODEL,
                    input=batch,
                    encoding_format="float"
                )
                # Extract embeddings from response
                batch_embeddings = [emb.embedding for emb in response.data]
                all_embeddings.extend(batch_embeddings)
            except Exception as e:
                print(f"Error embedding batch starting at index {i}: {e}")
                raise
        
        # Convert to numpy array and normalize
        embeddings = np.array(all_embeddings, dtype=np.float32)
        norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
        normalized = embeddings / norms
        
        return normalized
    
    def embed_single(self, text: str) -> np.ndarray:
        """Embed a single text, returning normalized vector."""
        return self.embed_batch([text], show_progress=False)[0]

def get_embedder(api_key: Optional[str] = None) -> Embedder:
    """Get an embedder instance with optional API key."""
    return Embedder(api_key)

if __name__ == "__main__":
    # Simple test
    embedder = get_embedder()
    test_texts = [
        "This is a test sentence.",
        "Another test sentence to embed."
    ]
    embeddings = embedder.embed_batch(test_texts)
    print(f"Embedded {len(test_texts)} texts to shape: {embeddings.shape}") 