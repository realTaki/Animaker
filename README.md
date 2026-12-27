# Animaker / Willow
A working character with articulated hands, procedural clothes and native thin cloth motion. Head/hair remain separate. See docs/willow-wardrobe.md and MIGRATION.md. npm ci; npm test; npm run build; open dist/willow-wardrobe.html. npm run export:glb produces five fitting/motion clips.

## Character authoring workflow

[Canonical design-to-3d skill](skills/design-to-3d/SKILL.md). The Willow role uses the same hands/body/materials APIs as Pilot; crown, optical geometry and garments use independent measured role profiles. See [Willow head study](docs/willow-head-study.md).

## Evaluation reference inputs

The role’s private [reference input archive](inputs/README.md) separates original creator visuals, generated design sheets, reference video and topology illustrations from modeling and QA outputs. See [the manifest](inputs/manifest.json) for exact hashes, provenance, actual angle limitations and missing turns. Existing role and reusable source trees are unchanged; the canonical shared [skill](https://github.com/realTaki/Animaker/tree/main/skills/) lives on main. This historical role implementation is not an artistic-likeness acceptance or a training dataset. Current research focuses on editable head and hair; whole-body reference inputs are archived for later work.
