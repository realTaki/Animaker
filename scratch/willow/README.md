# Willow

Willow editable head, hair, articulated body and preserved wardrobe motion; body/clothes remain out of current research scope. This is a prior technical research milestone, not artistic-likeness acceptance.

- [Reference inputs](inputs/README.md) · [provenance manifest](inputs/manifest.json)
- [Migration history](MIGRATION.md) · [shared modeling skill](../../skills/design-to-3d/SKILL.md)
- Source and profiles are local to this role. Reusable code stays in [base](../../base/README.md); only required role-specific compatibility implementations live in this role's `adapters/` where present.

From the repository root after `npm ci`:

    npm run willow:build
    npm run willow:export
    npm run willow:test

Generated files are untracked in `dist/willow/`. Input illustrations and video remain independent reference evidence, not our own model renders or known exact camera geometry. Missing/repeated views are listed in the manifest.

Frozen prior role-source Git commit: `86bcd6867034ca76678cfe8dcd93c88dc806ff89`; original tree: `5519bff5e658556362b623d080708a61af032ce3`. The historical full snapshot including legacy scripts and prior documentation can be recovered by that exact identity. See main research gate before making new model changes.
