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

Prior role-source successor: `8a6d2738085e32a52b145c35bbcd20067a726668`, tree `c154abff45202b5bcbea6464c3b1e5805be1c6d6`. This preserves the role snapshot except the historical creator-film file. The [history provenance map](../../docs/history-provenance.md) and migration receipt record the original measured snapshot. See main research gate before making new model changes.
