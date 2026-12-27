# Pilot

Physical editable Pilot model and portable GLB with independent optics and hair color. This is a prior technical research milestone, not artistic-likeness acceptance.

- [Reference inputs](inputs/README.md) · [provenance manifest](inputs/manifest.json)
- [Migration history](MIGRATION.md) · [shared modeling skill](../../skills/design-to-3d/SKILL.md)
- Source and profiles are local to this role. Reusable code stays in [base](../../base/README.md); only required role-specific compatibility implementations live in this role's `adapters/` where present.

From the repository root after `npm ci`:

    npm run pilot:build
    npm run pilot:export
    npm run pilot:test

Generated files are untracked in `dist/pilot/`. Input illustrations and video remain independent reference evidence, not our own model renders or known exact camera geometry. Missing/repeated views are listed in the manifest.

Frozen prior role-source Git commit: `a06050725706ba0107dccb9aa11911869aeae24f`; original tree: `88247606499421f2bb7871795514e0de51cfb8cd`. The historical full snapshot including legacy scripts and prior documentation can be recovered by that exact identity. See main research gate before making new model changes.
