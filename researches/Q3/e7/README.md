# Q3/e7 — Editable hair-card representation on actual anime geometry

**Status: active; independent validation and reproducible source packaging underway.**

**Question.** How accurately can compact control-point/width/thickness and root-oriented ribbon representations reproduce existing real anime hair components, at comparable complexity? Compare a CHARM-inspired editable representation, a HairDeck-inspired width/frame parameterization, and original-source extraction where applicable on actual game-model parts. The CPU study begins with known source geometry as an oracle representation test; image-to-3D reconstruction and any optional pretrained model baseline are distinct tasks.

**Evidence.** The original CPU protocol, source and held-view evaluation were frozen; preregistration manifest SHA-256 `7a6e7b5d1dc09329bf5eea41f705b2057dae709feda227042b48d64f7a3e4444`. Evaluate physical correspondence/shape, held rendered masks, topology, complexity, and runtime. The measured report and one current executable notebook will be published following independent review.

Related sources: [CHARM](https://github.com/hyz317/CHARM), [HairDeck paper](https://arxiv.org/abs/2610.40599), [actual dataset catalog](../../../references/README.md). Exact source assets are acquired externally according to provenance; use the original actual model only as the specified representation-test input and reference.
