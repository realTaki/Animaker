# AI-generated reference observations

Store independently generated non-original-asset reference images here only
after recording provenance alongside each output:

- output name and SHA256;
- source model ID (10000007), input reference variant/type and SHA256;
- generator/version/time, prompt/seed if available;
- ordered nominal yaw/elevation per image or panel and crop rules;
- known deviations, registration/pose confidence, visibility/occlusion;
- intended private research scope and rights status.

A requested angle is not calibrated truth. Do not equate these images
with actual renders of the source mesh, or use held source observations
to select fits. Keep AI reference rights/possible eventual public sharing
distinct from private reference generation. No original FBX or raw
vertex/normal data, texture, material, true render or depth here.

## Current generated inputs

The [manifest](manifest.json) records actual image files, SHA-256, source-anchor identities (hashes only), generation intent, nominal view labels, and limitations. Only the images from the independent image-generation step are present. Actual 640×640 frontal source renders and other true views remain private and external. Do not use the nominal angle labels as exact camera matrices.

- [head-with-hair-eight-view-ai.png](head-with-hair-eight-view-ai.png): Both profile directions are visible, but the final nominal 315 panel appears to favor the same side as 45; inferred volume, side locks and occlusion can drift. Not calibrated.
- [face-shell-eight-view-ai.png](face-shell-eight-view-ai.png): The generated interior/backface and thickness are imaginary, and may contradict actual one-sided source visibility. Never treat rear panel or shell thickness as measured geometry.
- [topology-ai-inferred.png](topology-ai-inferred.png): Labels explicitly AI-inferred, not source mesh. Lines are design hypotheses, not original connectivity, counts, source normals or validated topology.
