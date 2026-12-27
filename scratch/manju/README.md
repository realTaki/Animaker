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

Prior role-source snapshot: `19d4f2c6f67cb0b16e7dafa8ca2a27e18d5b3902`, exact original tree `2ade14aa36fdec8749f3156d943931787b6855a4`. The [history provenance map](../../docs/history-provenance.md) resolves its original recorded commit ID. See main research gate before making new model changes.
