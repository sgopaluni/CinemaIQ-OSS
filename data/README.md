# cinemaiq-data

Ingestion + indexing for the movie corpus.

## CLI

```bash
# load the committed 50-movie sample into local Qdrant
python -m cinemaiq.data ingest --source samples --limit 50

# pull from TMDb (requires TMDB_API_KEY in .env)
python -m cinemaiq.data ingest --source tmdb --limit 200
```

## Layout

```
data/
├── samples/movies.jsonl            # 50 committed movies for quickstart
└── src/cinemaiq/data/
    ├── __main__.py                 # python -m cinemaiq.data
    ├── cli.py                      # Typer app
    ├── ingestion/
    │   ├── tmdb.py                 # TMDb v3 API client (httpx, async)
    │   ├── imdb.py                 # IMDb sample loader (interim/non-bulk path)
    │   └── samples.py              # JSONL loader for committed samples
    └── pipelines/
        ├── chunker.py              # Movie → MovieChunk
        ├── embedder.py             # MovieChunk → vector (default: deterministic local)
        └── indexer.py              # vectors → Qdrant
```

The default embedder is a deterministic hash-based encoder so the Phase 1 stack
boots in <5 minutes without downloading model weights. Phase 2 swaps in
`BAAI/bge-large-en-v1.5` for real semantic search.
