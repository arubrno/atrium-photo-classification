## 1. Implementation

- [x] 1.1 `resolve_device` and a `device` argument of `get_embedder` and
      the backends; `OpenClipEmbedder` uses it
- [x] 1.2 `--device` on `embed`, `train`, `predict`, `evaluate`; passed
      to the embedder; crate parameter `device`
- [x] 1.3 Tests: resolution rule, crate parameter, missing CUDA error,
      option ignored with precomputed embeddings
- [x] 1.4 README usage
