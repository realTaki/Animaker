# Source-only replay and lineage

This study uses the CC0 **Sick** native ear, not the earlier Akane ear case. Review [original A/High/B](README.md), [feature-aware C extension](EXTENSION.md) and the one [current executed reader](experiment.ipynb). Original source archives, native selected patch geometry, true 96-point boundary, original held masks, generated carrier/candidate arrays, binary exports and textures are external private inputs/outputs; they are not included here.

For an authorized private replay, materialize the actual previously prepared study from the exact Sick v1.1 archive and the pinned donor/extraction helpers and verify the historical source digests. Use an independent fresh work directory matching the original study root and feature-retopo/ layout. The actual source driver in code/ is a path-portable copy of the pinned author code. Set:

- ANIMAKE_DONOR_WORK: authorized donor working root with private/Sick_v1.1.zip.
- ANIMAKE_REPO: the checked-out repository root.
- ANIMAKE_FBX_HELPERS: the matching [donor helper code](../../Q2/e18/code/).
- ANIMAKE_HEAD_OPT_HELPERS: the matching [head optimization helpers](../e13/code/head/).
- ANIMAKE_EAR_EVAL_SOURCE: absolute path to code/ear-evaluation-helpers.py in this archive; this is the same six required evaluator functions, extracted verbatim from the prior helper source (AST identity checked).

The original private file/protocol digests, normalized public driver digests and explicit adapter substitutions are recorded in [archive-lineage-readback.json](archive-lineage-readback.json). The author report and original author manifests are historical bytes. Verify private original dependency locks separately rather than treating a normalized path or an unavailable asset as proof that the historical original was locally reproduced. Current [manifest.sha256](manifest.sha256) binds the published source-safe files. This archive preserves already executed evidence; it does not claim a new fit, motion assessment or complete self-contained replay without those authorized inputs.
