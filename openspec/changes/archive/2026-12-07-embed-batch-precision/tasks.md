## 1. Implementation

- [x] 1.1 `embed_images(..., batch_size)`; `check_precision`; half
      precision in `OpenClipEmbedder`; backends take `precision`
- [x] 1.2 `--batch-size` and `--precision` on all four commands; crate
      parameters `batch_size` and `precision`
- [x] 1.3 Tests: batching, crate parameters, fp16 on CPU error, invalid
      batch size
- [x] 1.4 README usage
- [x] 1.5 Check on the GPU: So400m at batch 32 in fp16, fp16 vs fp32
      cosine on a few images (6 GB laptop GPU: peak 5.3 GB; 300 images
      on an RTX 4090: cosine to fp32 at least 0.99996)
