# Golden Q&A dataset

> Phase 2 introduces 10 hand-written Q&A pairs. Phase 5 expands to 30 covering: factual recall, multi-hop, ambiguous, out-of-scope, "I don't know" expected.

Each entry is one JSONL record:

```json
{
  "id": "g0001",
  "question": "Who directed Inception and what year did it release?",
  "expected_answer": "Christopher Nolan directed Inception. It released in 2010.",
  "expected_citations": ["tmdb:27205"],
  "category": "factual",
  "difficulty": "easy"
}
```

Categories: `factual`, `multi_hop`, `ambiguous`, `out_of_scope`, `idk_expected`.

Difficulty: `easy`, `medium`, `hard`.

Versioning: bump the file name (`golden-v2.jsonl`, ...) when changing semantics. Eval CI pins the dataset version it gates on.
