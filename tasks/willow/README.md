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
