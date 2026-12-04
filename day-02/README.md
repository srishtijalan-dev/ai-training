# Day 02: Mini Semantic Search Engine with FAISS

Semantic search over a small support knowledge base (12 sentences) using `all-MiniLM-L6-v2` embeddings and a FAISS index.

## Files
| File | Purpose |
|---|---|
| `assignment.ipynb` | Tasks 1-4: embeddings, FAISS index, search, interactive loop |
| `search_cli.py` | Task 4 as a standalone command-line program |
| `answers.md` | Task 5: reflection questions |
| `requirements.txt` | Python dependencies |

## Run
```bash
pip install -r requirements.txt
python search_cli.py        # interactive CLI, type 'exit' to quit
jupyter notebook assignment.ipynb
```

## How it works
1. Embed the knowledge-base sentences (384-dimensional vectors).
2. L2-normalise them and add to `faiss.IndexFlatL2(384)`.
3. Embed and normalise the query, then `index.search(query, k=3)`.
4. Score shown = cosine similarity = `1 - L2 distance / 2` (valid because vectors are normalised).

## Troubleshooting
- `CERTIFICATE_VERIFY_FAILED` when downloading the model: the code already points Python at the system certificates; if it persists, use a different network (for example a phone hotspot).
- First run downloads the model (about 90 MB), so it takes a moment.
