# Willow

Editable Willow head, hair, articulated body, and wardrobe study (current research focus is head and hair).

- [Reference inputs](inputs/README.md) · [manifest](inputs/manifest.json)
- [Continuous face / semantic feature study](studies/semantic-face-patch/README.md)
- [Segmented groom G18 — current source study](studies/segmented-groom/README.md)
- [Migration history](MIGRATION.md) · [modeling skill](../../skills/design-to-3d/SKILL.md)

**Benchmark objective.** Reconstruct the face and hairstyle from the registered Willow designs; maintain editable head–neck/hair interfaces and articulate the body and wardrobe in subsequent stages. Evaluate using the [common task contract](../README.md) and the exact registered inputs.

From the repository root:

```sh
npm run willow:build
npm run willow:export
npm run willow:test
```

Build outputs write to untracked `dist/willow/`. Historical snapshot commit: `86bcd6867034ca76678cfe8dcd93c88dc806ff89` (tree `5519bff5e658556362b623d080708a61af032ce3`).

### Scoped rear hair follow-up

The [G30→G42 rear-return study](studies/segmented-groom/rear-return-curls/README.md) preserves 18,216 triangles, 18 self and 88 interclump strict pairs, and zero measured current-head pairs while dividing two source-observed rear curl boundaries into 29 closed editable clumps. Local outer rear IoU .641→.793 improves, but side-source support falls. The [G30 layered groom](studies/segmented-groom/README.md) remains the existing whole-groom preview; production stays unchanged.

The [G43 root-seating diagnostic](studies/segmented-groom/rear-return-curls/root-seating/README.md) removes all 32 U3/R1 target contacts while retaining the shape; the new severe edge turn fails the technical gate, 7/8. G42 research and the complete role export stay fixed.


- [Independent full-character practice rebuild · Dec 28 WIP](studies/skills-rebuild-20261228/experiment.ipynb): actual source-grounded new editable GLB, recorded build/review time and physical/matched-view evidence. Rejected for production/art; current role default is unchanged.

- [Historical source-visible rear coat interface · V1/V2](studies/coat-rear-interface/experiment.ipynb): actual V1 rejects 5/7; V2 localized 7/7 preserves rear source rail while adding236T of observed central drape and preserving native owner seam. Existing production and current practical role candidate unchanged; not a complete garment/art pass.

- [Historical actual strict-contact visibility V3/V4c](studies/hair-contact-visibility/experiment.ipynb): measured same eight native views, 96 independent probes, covered/exposed/unknown distinct. V4c improves rest scalp visibility but worsens strict and exposed contact burden. Actual role WIP, no current role/default or art promotion.

- [Second practical role reconstruction · Dec 29 V3–V10 WIP](studies/practical-round2-20261229/experiment.ipynb): actual paired-sheet groom, local witness-guided depth and sleeve, rejected V7 source-only guide placement, V8 native ordering, V9 measured asymmetric width and V10 terminal group. [Original source/geometry identities and scoped measurements](studies/practical-round2-20261229/README.md). No whole art/default promotion.
