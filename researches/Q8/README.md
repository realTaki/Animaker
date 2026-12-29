# Q8 — Resource-efficient learned 3D generation and editable latent prediction

**Status:** active source/operational qualification; optimized A pure-development prerequisite STOP (e1), completed scoped finite-search rejection (e2), and no completed learned-versus-procedural A/B result (programmatic inverse modeling remains the primary active route).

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

General feed-forward generators produce triangle soups rather than layered editable anime topology, making them useful optional coarse-initialization baselines (e.g., on Kaggle GPU) to compare against our CPU-first procedural pipeline on 3D fidelity, editability, and total cost.

## Actual experiment checkpoints

- [e1 — Actual native expression inverse source and pure-A checkpoints](e1/experiment.ipynb): Original Willow R49 72-source STOP5/6 then 73-source4/4; actual pure A development200.077s operational STOP, B/held/candidate/stock not reached. Separate 41-source static-cache5/6 STOP (all raw+73 feature bits exact, median forward .232→.0386s, no tie); separate7 actual native anchor diagnostic6/6 source-only PASS,24 transitions/five final-visible mobile/mobile, one static/mobile intermediate. No A/B scientific result. Separate optimized exact-forward A20/20 pure-dev,854 trials/max58≤81,39.268s under200s cap; all coefficient gates pass, Joy native moved mean1.125125mm>1, pure-development prerequisite STOP. No B/held/final candidate/native/stock comparison; no matched full speed ratio or learned superiority.
- [e2 — Actual native pure-expression finite search](e2/experiment.ipynb): Same native Willow R49, 28 new fixed source pure subframes; first import-only STOP before acquisition, exact dependency repaired and source 5/5. A axis vs M generic signed-pair block poll, same 73 features and 81-call ceiling, actual calls 1,197→1,986 (max 56/79). Both 3/4 clip absolute; M 0/4 comparative strict reject, mean moved RMS .484021→.661796mm and only 4.39% feature-loss reduction. True 28/28 zero loss, candidate 3/28 each; six ClosedSmile zero-loss occurrences have small nonzero shape errors, unlike positive-loss Joy misses. No exact distinct-source-control collisions in sampled roster; no global identifiability, learned B, held mixture, stock or optimizer-family conclusion.
