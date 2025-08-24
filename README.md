# AskBucky Course Search

A tool for searching and comparing UW-Madison courses using embeddings and natural language.

## Setup

1. Create a Python virtual environment and install dependencies:
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install ingest dependencies
pip install -r ingest/requirements.txt

# Install index dependencies
pip install -r index/requirements.txt
```

2. Set up OpenAI API key:
```bash
# Create .env file
echo "OPENAI_API_KEY=your_key_here" > .env
```

3. Process course data:
```bash
# Generate chunks
python ingest/ingest.py --csv uw_courses_all_detailed.csv

# Build search index
python index/build_faiss.py
```

This will:
- Read the course CSV file
- Generate chunked records with ~500 token size and ~100 token overlap
- Output processed data to `data/chunks.jsonl`
- Create FAISS index and metadata in `data/faiss.index` and `data/meta.parquet`

## Searching

Search the course database:
```bash
python index/search_local.py --q "easiest MQR class in CS" --k 5
```

## Testing

Run the unit tests:
```bash
python -m unittest ingest/test_ingest.py
```

## Data Format

The output `chunks.jsonl` contains one JSON record per line with fields:
- `course_code`: Primary identifier (e.g., "CS 252")
- `chunk_id`: Sequential ID for chunks within a course
- `course_title`: Course title
- `text`: Chunked content including title, description, requisites, outcomes, and audience
- `subject_code`: Department code
- `subject_name`: Department name
- `course_number`: Course number
- `course_designation`: Array of course designations
- `breadth`: Array of breadth requirements
- `level`: Course level (e.g., "Undergrad")
- `ls_credit`: L&S credit category
- `repeatable_for_credit`: "Yes" or "No"
- `last_taught`: Last term offered
- `credits`: Number of credits

The search index files contain:
- `faiss.index`: FAISS vector index with cosine similarity
- `meta.parquet`: Metadata for each vector including all fields from chunks.jsonl plus:
  - `vector_dim`: 1536 (OpenAI text-embedding-3-small)
  - `normed`: true (vectors are L2-normalized) 