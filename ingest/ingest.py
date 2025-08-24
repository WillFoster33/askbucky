#!/usr/bin/env python3
import argparse
import json
import os
from pathlib import Path
from typing import Dict, List, Optional, Union

import pandas as pd
from tqdm import tqdm

def normalize_list_field(field: Union[str, float]) -> List[str]:
    """Normalize fields that contain lists separated by ; or ,"""
    if pd.isna(field):
        return []
    items = str(field).replace(';', ',').split(',')
    return [item.strip() for item in items if item.strip()]

def create_chunk_text(row: pd.Series) -> str:
    """Create the chunk text from course fields"""
    parts = []
    
    # Always include title
    parts.append(str(row['course_title']))
    
    # Add description if available
    if not pd.isna(row['description']):
        parts.append(str(row['description']))
    
    # Add requisites if available
    if not pd.isna(row['requisites']):
        parts.append(f"Requisites: {row['requisites']}")
    
    # Add learning outcomes if available
    if not pd.isna(row['learning_outcomes']):
        parts.append(f"Outcomes: {row['learning_outcomes']}")
    
    # Add audience if available
    if not pd.isna(row['audience']):
        parts.append(f"Audience: {row['audience']}")
    
    return "\n".join(parts)

def chunk_text(text: str, target_size: int = 500, overlap: int = 100, max_size: int = 1200) -> List[str]:
    """Split text into chunks with overlap"""
    # If text is shorter than max_size, return as single chunk
    if len(text) <= max_size:
        return [text]
    
    chunks = []
    start = 0
    
    while start < len(text):
        # Find a good break point around target_size
        end = min(start + target_size, len(text))
        
        # If we're not at the end, try to break at a newline or period
        if end < len(text):
            # Look for newline first
            newline_pos = text.rfind('\n', start, end)
            period_pos = text.rfind('. ', start, end)
            
            # Use the latest break point found
            if newline_pos > start:
                end = newline_pos
            elif period_pos > start:
                end = period_pos + 1
        
        # Ensure we don't exceed max_size
        chunk = text[start:min(end, start + max_size)]
        chunks.append(chunk)
        
        # Move start position back by overlap for next chunk
        start = max(0, end - overlap)
        
        # If we're near the end, just include the rest
        if len(text) - start < target_size:
            if start < len(text):
                chunks.append(text[start:])
            break
    
    return chunks

def process_course(row: pd.Series, chunk_idx: int = 0) -> List[Dict]:
    """Process a single course row into one or more chunk records"""
    # Create the full text for chunking
    text = create_chunk_text(row)
    
    # Generate chunks
    text_chunks = chunk_text(text)
    
    # Create records for each chunk
    records = []
    for i, chunk_text in enumerate(text_chunks, chunk_idx):
        record = {
            "course_code": row['course_code'],
            "chunk_id": i,
            "course_title": row['course_title'],
            "text": chunk_text,
            "url": "",  # Optional, blank as specified
            "subject_code": row['subject_code'],
            "subject_name": row['subject_name'],
            "course_number": row['course_number'],
            "course_designation": normalize_list_field(row['course_designation']),
            "breadth": normalize_list_field(row['breadth']),
            "level": row['level'],
            "ls_credit": row['ls_credit'] if not pd.isna(row['ls_credit']) else "",
            "repeatable_for_credit": row['repeatable_for_credit'] if not pd.isna(row['repeatable_for_credit']) else "No",
            "last_taught": row['last_taught'] if not pd.isna(row['last_taught']) else "",
            "credits": row['credits'] if not pd.isna(row['credits']) else None
        }
        records.append(record)
    
    return records

def main():
    parser = argparse.ArgumentParser(description='Process UW course data into chunks')
    parser.add_argument('--csv', required=True, help='Path to input CSV file')
    args = parser.parse_args()
    
    # Create output directory if it doesn't exist
    output_dir = Path('data')
    output_dir.mkdir(exist_ok=True)
    
    # Read CSV file
    print(f"Reading {args.csv}...")
    df = pd.read_csv(args.csv)
    
    # Process each row and generate chunks
    all_chunks = []
    chunk_idx = 0
    
    print("Processing courses...")
    for _, row in tqdm(df.iterrows(), total=len(df)):
        chunks = process_course(row, chunk_idx)
        all_chunks.extend(chunks)
        chunk_idx += len(chunks)
    
    # Write chunks to JSONL file
    output_file = output_dir / 'chunks.jsonl'
    print(f"Writing {len(all_chunks)} chunks to {output_file}...")
    
    with open(output_file, 'w') as f:
        for chunk in all_chunks:
            f.write(json.dumps(chunk) + '\n')
    
    print(f"Processed {len(df)} rows into {len(all_chunks)} chunks")

if __name__ == '__main__':
    main() 