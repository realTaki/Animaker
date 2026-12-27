# Animaker

Private procedural 3D asset modeling and multi-view fitting library, with an anime-character workflow.

## Canonical workflow

[Repository modeling skill](skills/design-to-3d/SKILL.md) · [Authoring topology and deformation](skills/design-to-3d/references/topology-and-deformation.md)

1. Start with one or two design images when needed. Generate a coherent multi-view reference, then prefer a controlled 360-degree reference video; otherwise collect at least eight distinct views around the asset. For a character isolate bare head, dressed head and whole body in A-pose. Use equivalent part or layer separation for other asset types. Include useful close-ups. Record provenance or external source paths, source hashes, frame/time selection, camera, pose and scale metadata. Raw private/copyrighted references stay outside Git.
2. Calibrate camera and pose before measuring. Start with the neutral fully 3D bare head and bare body, then add hair, clothing and expressive components separately. Compare the reference against actual rendered geometry from matching cameras; overlay silhouettes, visible feature outlines and occlusion.
3. Begin with a low-polygon controllable cage and progressively refine/sculpt. Persist accepted [editable numeric assets](base/neutral-study/editable-asset.md) and trusted ordered identities. Use [small-cage residual propagation](base/neutral-study/cage-edit-propagation.md) only for bounded edits; independently test full-mesh intersections and affected attachments/poses because a local geometric pass is not a global collision guarantee. Freeze stable vertex correspondence, triangle winding, UVs and skin weights once topology is accepted. A vertex count match is not correspondence. Intentional remeshing creates a new version with fresh correspondence validation.
4. Iterate across registered views, retain held-out angles, and render continuous turns. Accept improvements in geometry only after unseen views and motion confirm the fit. Keep optional stylized drawing separate from the physical neutral geometry.
5. Use shared shape, rig, material, weight and cloth functions for subsequent characters. Layer hair, garments and other components on the neutral model. Check layered fit and collisions under motion. Record role parameters, exact source identifiers and runnable evidence; do not hard-code a reference character's dimensions or artwork into base.

## Layout
- base/: reusable geometry, rig, drawing and materials, motion, fitting, runtime and QA. No role imports/assets.
- reference/: independent calibration roles and measured profiles.
- scratch/: independent new characters, with analogous model/profile/pose/cloth/motion/preview layout.
- skills/: one canonical authoring workflow, topology guide and reusable acquisition/review prompt templates.
- tools/: offline build and verification.

Main is role-independent. Branches pilot, willow and manju retain separate accepted development snapshots. Transitional overlapping neutral-study helpers will be consolidated only after verifying reuse.

## Test

Node 20+ and Python 3.12: python -m pip install -r base/qa/requirements.txt; npm ci; npm test. The base graph must resolve without a role, and asset-free topology and strict crossing regression fixtures must pass. For two neutral-rest GLB exports:
    python base/qa/topology_gate.py OLD.glb NEW.glb --node Face --keep JOINTS_0 --keep WEIGHTS_0
When stable UVs are frozen also use --keep TEXCOORD_0. The gate checks decoded indices and selected attributes, rather than vertex counts.

For an optional real WebGL material regression, install Python Playwright/Pillow/NumPy and use `CHROMIUM_PATH=/path/to/chromium python tools/qa/check-shadow-material.py`. It verifies an ordinary PCF casting box and receiving surface under two light directions, exact no-caster and shadow-disable behaviour, without a character or network service. The toon shader includes Three’s depth-packing functions only when shadows are enabled; disabled-shadow rendering retains the existing path.

## Origin

Original upstream project: Andrew DiZenzo's [anime-pilot](https://github.com/andrewtdiz/anime-pilot), MIT; LICENSE retained. Base from accepted Pilot 6a98a361bf20509a19c96150eb280b2be99cb9fe, independently tested garment and neutral-study methods, and the generic topology QA. Raw reference media, private credentials, caches and generated model artifacts are not in this repository. Each role carries source commit and tree provenance in MIGRATION.md.
