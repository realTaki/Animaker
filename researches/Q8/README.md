# Q8 — Resource-efficient learned 3D generation and editable latent prediction

**Status:** planned / lower-priority backlog (programmatic inverse modeling remains the primary active route).

**Question.** Can a compact learned multiview representation and editable procedural decoder (e.g., JEPA-style latent prediction) recover editable anime heads/hair more efficiently than large feed-forward image-to-3D models while preserving clean topology and semantic controls?

## Representation precedents

- [I-JEPA](https://arxiv.org/abs/2301.08243) motivates predicting missing target representations in latent space rather than raw pixels.
- [CrossJEPA](https://arxiv.org/abs/2511.18424v1) (14.1M trainable params excluding frozen image teacher, ~6 GPU-hours) predicts rendered-view embeddings from point clouds (`94.2%` ModelNet40, `88.3%` ScanObjectNN linear probe).
- [Point-JEPA](https://arxiv.org/abs/2404.16432v6), [3D-JEPA](https://arxiv.org/abs/2409.15803v1), and [SR-JEPA](https://arxiv.org/abs/2608.05774v1) explore 3D point-cloud/scene latent prediction. Pairing a compact learned latent with an editable procedural decoder could bridge representation learning and clean artist topology.

## Published feed-forward 3D baselines (author-reported specs)

| System & sources | Model / repo size | Reported inference VRAM | Disclosed training context |
|---|---|---|---|
| Hunyuan3D 2.1 — [paper](https://arxiv.org/abs/2506.15442), [code](https://github.com/Tencent-Hunyuan/Hunyuan3D-2.1), [HF](https://huggingface.co/tencent/Hunyuan3D-2.1/tree/main) | 3.3B shape + 2B paint (14.9 GB repo) | 10 GB shape / 21 GB paint / 29 GB combined | >100k shape & >70k texture assets; ~180 GPU-days for paint |
| Hunyuan3D-Omni — [paper](https://arxiv.org/abs/2509.21245), [code](https://github.com/Tencent-Hunyuan/Hunyuan3D-Omni), [HF](https://huggingface.co/tencent/Hunyuan3D-Omni/tree/main) | 3.3B (25.7 GB repo) | 10 GB | Adds point-cloud, voxel, bbox, and skeleton conditioning |
| TRELLIS.2 — [paper](https://arxiv.org/abs/2512.14692), [code](https://github.com/microsoft/TRELLIS.2), [HF](https://huggingface.co/microsoft/TRELLIS.2-4B/tree/main) | 4B (16.2 GB repo) | >=24 GB | Sparse VAE (16 H100s) + three ~1.3B DiTs (32 H100s each); ~800k assets × 16 views |
| TripoSG — [paper](https://arxiv.org/abs/2502.06608), [code](https://github.com/VAST-AI-Research/TripoSG), [HF](https://huggingface.co/VAST-AI/TripoSG/tree/main) | 1.5B checkpoint (7.95 GB repo) | >=8 GB | 2M shape dataset; scale-up program ~3 weeks on 160 A100s + VAE 12 days on 32 A100s |
| Stable Fast 3D — [paper](https://arxiv.org/abs/2408.00653), [code](https://github.com/Stability-AI/stable-fast-3d), [HF](https://huggingface.co/stabilityai/stable-fast-3d/tree/main) | 4.02 GB single safetensors file | ~6 GB | Feed-forward single-image mesh + UV/material (~0.5 s on H100) |

General feed-forward generators produce triangle soups rather than layered editable anime topology, making them useful optional coarse-initialization baselines (e.g., on Kaggle GPU) to compare against our CPU-first procedural pipeline on 3D fidelity, editability, and total cost. See also [references/literature-image-to-3d-jepa.md](../../references/literature-image-to-3d-jepa.md).
