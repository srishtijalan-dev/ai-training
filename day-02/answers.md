# Day 02: Reflection Questions

## Q1. What is the difference between `IndexFlatL2` and `IndexFlatIP`? When would you use each?

Both are **flat (brute-force, exact)** indexes: they compare the query against every stored vector. They differ only in the similarity measure.

| | `IndexFlatL2` | `IndexFlatIP` |
|---|---|---|
| Measure | (Squared) Euclidean distance, the straight-line distance between two vectors | Inner product (dot product) |
| Best result | **Smallest** value | **Largest** value |
| Takes into account | Both direction and magnitude | Direction and magnitude (the dot product grows with vector length) |

**When to use each**
- **`IndexFlatL2`**: when absolute distance in the vector space matters, for example image or other feature embeddings where vector size carries meaning.
- **`IndexFlatIP`**: for dense text retrieval models trained with dot-product similarity. Combined with **L2-normalised vectors**, the inner product *is* the cosine similarity, which makes it the most direct way to do cosine search for text.

In this assignment I used `IndexFlatL2` on normalised vectors. That gives the same ranking as `IndexFlatIP`, and the cosine score can be recovered as `1 - distance / 2`. Using `IndexFlatIP` would return the cosine similarity directly, with no conversion.

## Q2. Why do we normalise embeddings before adding to FAISS when we want cosine similarity?

FAISS has no built-in cosine index. Cosine similarity measures only the **angle** between vectors, but L2 distance and the inner product are also affected by vector **length** (magnitude). Without normalisation, a vector with a larger magnitude can look "closer" or "more similar" even if it points in a different direction.

`faiss.normalize_L2()` rescales every vector to length 1. For unit vectors, the measures become equivalent:

- Dot product: `a · b = cos(θ)`, which is exactly the cosine similarity.
- Squared L2 distance: `||a - b||² = ||a||² + ||b||² - 2(a · b) = 2 - 2cos(θ)`.

So ranking by smallest L2 distance gives the same order as ranking by largest cosine similarity, and `cosine = 1 - L2² / 2`. The query vector must be normalised too, otherwise the equivalence breaks.

Normalising also matches the reason cosine is preferred for text: a long document and a short summary on the same topic have different magnitudes but similar directions, and direction carries the meaning.

## Q3. FAISS uses ANN search. What does "approximate" mean here and why is it acceptable?

**What "approximate" means.** An exact search compares the query with all `N` vectors, which costs O(N). That becomes too slow for millions of vectors with hundreds of dimensions. ANN algorithms (for example **HNSW** graphs or **IVF** clustering) organise vectors in a structure so that only a small part of the data is examined. The result is *very likely* to contain the true nearest neighbours, but it is **not guaranteed**: occasionally a true top-k neighbour is missed and a slightly less similar vector is returned instead. This is measured as **recall** (for example 95-99% of the true top-k found).

**Why it is acceptable**
- **Speed and scale:** search time becomes sub-linear, so latency drops from seconds to milliseconds, and memory and compute costs fall.
- **Tunable trade-off:** parameters (`nprobe` in IVF, `efSearch` in HNSW) let you trade some speed for higher recall, so accuracy can be raised to the level the application needs.
- **Embeddings are already approximate:** an embedding is a lossy representation of meaning, so a tiny difference in ranking between two near-identical candidates rarely changes what is useful to a user.
- **Retrieval is only one stage:** in RAG, the top-k chunks go to an LLM, and a missed or swapped neighbour with almost the same score usually has little effect on the final answer.

**Note about this assignment:** `IndexFlatL2` is *not* approximate. It is exact brute-force search, which is fine for a knowledge base of 12 sentences. Approximate indexes such as `IndexHNSWFlat` or `IndexIVFFlat` become worthwhile when the data grows to hundreds of thousands of vectors or more.
