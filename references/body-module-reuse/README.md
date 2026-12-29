# Existing body / hand reuse — actual source readback, not a new modeling result

A 2026-12-28 read-only review identified reusable Pilot-derived code already present in the historical Willow pipeline. The native geometric replay on the exact old Willow GLB (SHA-256 `3a81d9959714a92691ab2fdb69aae35304d35587ec9a7019f0e108cb8414d751`) reproduced four existing modules using the current shared code, comparison of native GLB positions/indices and positive skin weights by bone name. **No new role fit or density reduction was attempted.** These historical modules are relatively dense; their existence and exact replay do not qualify their appearance, motion or the budget for a new character.

| Native old Willow module | Vertices | Triangles | Exact P/I / named positive weights |
|---|---:|---:|---|
| Shoulders and nape | 12,358 | 24,712 | yes |
| Hands, articulated fingers | 9,702 | 18,364 | yes |
| Bare left leg | 1,665 | 3,168 | yes |
| Bare right leg | 1,665 | 3,168 | yes |
| **Total** | | **49,412** | 4/4 |

Measured source replay elapsed 1.5665 seconds inclusive of the probe's native generation and readback; maximum normalized weight-sum residual 4.47e−8. Time is not a new-role modeling or quality benchmark. The exact original [scalar receipt](receipt.json) has SHA-256 `223c7e4832c63a216334ec963c377814bb0729a6bde18580c133218ebdf55347` and records original module dimensions, hashes and comparisons. Original source review commit `5c90797370d70218c6589959b2ed6c8d43b8eeaa`; shared body/rig/garment and relevant role source code was unchanged through the census release. Original probe SHA-256 `df956d69303eeb5cf6c8c151fb5fc64b8ab78869761752ea768d3fce3b798416`; the archived [probe](probe.ts) has only an explicit input-path / known-source hash guard adapter (archive SHA-256 `1b05cf326b04284e668cbdd140516513fe7ddee69b3b2f25c141de065e52427c`). Original source-review note SHA-256 `f4262709bdb99b1a7ad984dc82796b1a4f9c6748409c38659170fca2156d647e`. The original local fixture remains external; no model binary or new geometry is published. The archive owner checked receipt arithmetic and compiled the source adapter without rerunning generation.

## Use what exists before constructing new primitives

- [Shared body](../../base/model/body.ts) exposes `BodyProfile` and `createBody`, `figureOf`, `rim`, and `flesh`: measured torso/arm/leg sections; chest/back relief, blended neck, clavicle, trunk, arm support, and normalized anatomical weighting. Existing [Pilot profile](../../tasks/pilot/profile/body.ts) and [Willow profile](../../tasks/willow/profile/body.ts) share identical inherited starting values, not measured same-role anatomy. Fit a new `BodyProfile` to each actual role rather than carrying these values forward.
- [Shared indexed form/carve](../../base/model/form.ts), [seams](../../base/model/seams.ts), [weights](../../base/model/weights.ts) and [hand factory](../../base/model/hand.ts) implement surface extraction, clipping/hem, named normalized skinning, tapered fingers, palms and thumb-web support. Select role-specific hand and [humanoid rig](../../base/rig/humanoid.ts) profile parameters, preserve joint names and axes, and compare actual bent geometry. Existing glove/cuff and sampling defaults are not universal bare-hand settings.
- [Pattern tools](../../base/garments/pattern.ts) and [surface panels](../../base/garments/edge-sheet.mjs) use actual garment support. The historical [Willow wardrobe adapter](../../tasks/willow/cloth/wardrobe.ts), [Pilot torso](../../tasks/pilot/cloth/torso.ts), [Pilot trouser pelvis/thigh support](../../tasks/pilot/cloth/trousers.ts) and [Pilot boot construction](../../tasks/pilot/cloth/boots.ts) provide concrete usage examples. Reuse the support construction/shape contract where suitable; measure the new design's shirt, skirt, boots or garment constraints independently rather than copying an unrelated costume.
- The fresh role exercises [Pilot](../../tasks/pilot/studies/skills-rebuild-20261228/README.md), [Manju](../../tasks/manju/studies/skills-rebuild-20261228/WORKFLOW.md) and [Willow](../../tasks/willow/studies/skills-rebuild-20261228/README.md) use selected existing face/hair tools but employ new local body construction instead of the older shared body/hand profile path. This is an actual opportunity to try those existing operators, not evidence that they will automatically solve a new role.

For the next applicable body pass, inspect the operator map and historical adapter, measure the role's scale, cross-sections and arm/leg/neck joint stations (mark garment-covered hidden skin as uncertain). Freeze the source gauge, head/neck seam, named skeleton/bind and protected parts. Try an economical role-specific body/hand support field, fit garment rails to it, then use fixed multiview color/clay/wire, visible shape, contact, named weights and real comparable poses. Separate density from shape: a new fitted body vs an independent rough loft changes both; a density experiment should vary sampling of the **same fixed field**. Retain the historical result rather than setting its 49,412 triangle count as a target.

Optional readback of the exact old modules only: use the existing repo dependencies, an exact locally authorized historical Willow GLB, and a writable scratch directory. From repository root, bundle the historical source probe with the pinned shared operators, then pass the exact source GLB path. No role geometry is written.

```bash
node --input-type=module - /your/new/scratch <<'JS'
import {build} from 'esbuild';
import fs from 'node:fs';
const d=process.argv[2];
await build({stdin:{contents:fs.readFileSync('references/body-module-reuse/probe.ts','utf8'),
  resolveDir:process.cwd(),sourcefile:'body-reuse-probe.ts',loader:'ts'},
  bundle:true,format:'esm',platform:'node',target:'node20',outfile:d+'/probe.mjs'});
JS
node /your/new/scratch/probe.mjs /your/local/exact-historical-willow.glb
```

Compare the four actual named module rows from the original receipt; elapsed time is machine-dependent. The readback is an existence/reuse check only (no new role, head, full garment, fit or art claim).


## Optional density control with fixed leg interfaces

Use [sampleBodyLeg](../../base/model/body-leg-sampler.ts) when the existing measured role-specific `Figure.leg` describes the required anatomy and you need independent sampling control. Keep the same `BodyProfile`, `Rig`, part range, seam and native joints; profile adjustment and tessellation are separate operations. The adapter is not called by role defaults.

```ts
import {sampleBodyLeg} from '../../base/model/body-leg-sampler';
const fig = createBody(measuredRoleProfile).figureOf(rig);

// Historical density, equivalent to the old direct grid call.
const full = sampleBodyLeg(fig, 1, lowerY, upperY).stamp;
// Same shape and 36 lateral stations, half the longitudinal stations.
const {stamp, sourceIndex} = sampleBodyLeg(fig, 1, lowerY, upperY, 0,
  {radial:36, longitudinal:22},
  {radial:36, longitudinal:44, position:previousNativeP, normal:previousNativeN});
```

All dimensions use the existing role metre/rest coordinates. In protected-reference mode the lateral station count stays fixed and the old longitudinal count must be divisible by the new count. The physical endpoint positions must agree exactly as Float32; endpoint normals are copied from the qualified reference. `sourceIndex` maps subset stations, so approved native skin weights can be read from the corresponding previous row **only for the same weight rule and rig**. Use a fresh appropriate weight evaluation otherwise. Check actual source input arrays for finite coordinates/normals and source identity; verify physical openings, seam attachment, context contacts and native poses on the exported asset. This sampler does not close trouser/boot openings, fit hidden skin or solve rear garment visibility.

Actual earlier Willow measured role-specific width correction, then matched same-profile A/B sampling: 36×44→36×22 reduces both leg surfaces 6,336→3,168T. Default old native P/I is exact, both frozen A/B P/N/I are individually reproduced, both protected endpoint P/N rings and mapped native joint/weight rows are exact; shared posed vertex coordinates are exact; 213 other primitives, native metadata and prior animation channels were preserved in the actual role run. In three observed rest directions B/A IoU 99.81–99.88%, contour mean .022–.074mm; historical sampled stride pose 99.91%, .039mm. The strict original result remains **6/8, rejected overall**: inherited rear coat obscures the entire leg in both arms, so all-view silhouette/contour thresholds fail. The engineering equivalence is useful; it is not fresh fit or whole-role art acceptance.

[Optional sampler verification receipt](leg-sampler-adoption.json). `npm run check:body` includes the deterministic sampling/mapping contract on its existing simple unit fixture. To verify actual historical native equality from the four authorized external original artifacts, compile then run the source-only adapter (no refit, no pose or rendering run):

```sh
./node_modules/.bin/esbuild references/body-module-reuse/verify-leg-sampler.ts \
  --bundle --platform=node --format=esm --target=node20 --outfile=/tmp/verify-leg-sampler.mjs
node /tmp/verify-leg-sampler.mjs "$OLD_WILLOW_GLB" "$FROZEN_FIT_JSON" "$A_GLB" "$B_GLB"
```

[Exact-input verifier](verify-leg-sampler.ts) checks all four hashes before opening the known meshes and reproduces the original four-row sampler equivalence result without copying geometry into the repository. No default profile or native model is changed.
