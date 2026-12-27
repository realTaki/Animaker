# Manju

Independent Manju neutral head, hair and editable expression study. This is a prior technical research milestone, not artistic-likeness acceptance.

- [Reference inputs](inputs/README.md) · [provenance manifest](inputs/manifest.json)
- [Migration history](MIGRATION.md) · [shared modeling skill](../../skills/design-to-3d/SKILL.md)
- Source and profiles are local to this role. Reusable code stays in [base](../../base/README.md); only required role-specific compatibility implementations live in this role's `adapters/` where present.

From the repository root after `npm ci`:

    npm run manju:build
    npm run manju:export
    npm run manju:test

Generated files are untracked in `dist/manju/`. Input illustrations and video remain independent reference evidence, not our own model renders or known exact camera geometry. Missing/repeated views are listed in the manifest.

Frozen prior role-source Git commit: `eddf0b159dbad0dc18681c24f4c8196acbe8e128`; original tree: `2ade14aa36fdec8749f3156d943931787b6855a4`. The historical full snapshot including legacy scripts and prior documentation can be recovered by that exact identity. See main research gate before making new model changes.
