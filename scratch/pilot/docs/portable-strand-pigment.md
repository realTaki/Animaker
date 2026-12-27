# Hair paint in a standard glTF viewer

`npm run export:cage` emits `dist/anime-pilot-quad.glb`. Its material now has a normal, standard sRGB base-color texture on UV set 1; per-strand bands, dark marks and blue underlayers travel with the animated mesh. No custom shader, Clay or external image is required to view or export. Lighting, eye-dependent band movement, rim highlights, ink outlines and secondary physics are **not** part of this bake. The web preview may consequently look quite different, especially on skin. The earlier neutral and fixed working GLBs are not this final asset.

## Authoring another character

- `base/drawing/ribbon-atlas.ts` packs actual connected, indexed strip grids into padded charts. Supply a consistent cross-strip column label per vertex, a longitudinal hint (larger at the root), density per chart and an explicit predicate only for uniform swatches. It preserves source indices. Non-rectangular, ambiguous or folded strips must be corrected or author-unwrapped instead. It is not a general mesh unwrap.
- `scratch/pilot/tools/portable/pilot-groom-atlas.ts` binds **this** role's mesh and drawing channels, identifies genuinely solid domains and chooses texel density. A different groom needs its own binding and paint, not a copy of Pilot's colors in the base library. The PNG and manifest under `scratch/pilot/texture/` are generated from the role's authored rest-space GLSL. No concept image, video or render is used by the bake.
- `scratch/pilot/tools/portable/bake-ribbon-pigment.py` rasterizes interpolated drawing coordinates in the second atlas, performs linear-to-sRGB conversion, and extends island colors into gutters. Differences in renderers' lighting remain intentional.

### Rebuild a changed painting

The default export checks the input mesh/chart/shader signature and supplied PNG digest. If changing the strip layout, immutable drawing attributes or pigment shader intentionally invalidates the map, running the export still produces the intermediate `dist/quad-head-optics.glb` and bundled role adapter before reporting the stale map. From this role checkout:

    node dist/retopo-pilot-groom-atlas.mjs prep dist/quad-head-optics.glb dist/groom-paint
    python scratch/pilot/tools/portable/bake-ribbon-pigment.py dist/groom-paint
    cp dist/groom-paint.png scratch/pilot/texture/groom-pigment.png
    cp dist/groom-paint.manifest.json scratch/pilot/texture/groom-pigment.manifest.json
    npm run export:cage
    npm run check:ribbon-atlas

Only offline rebaking needs Python with NumPy, SciPy, Pillow, Playwright and Chromium (`CHROMIUM_PATH` can select an installed Chromium). No raw intermediates from `dist/` belong in the role source tree. Compare the finished asset both under a second light and during an embedded animation in an unmodified glTF viewer.

### Pilot: compare a change to the crown painting

The authored front, oblique and side panels are independently registered to a 412 px crown-to-chin height. There is no lateral stretch. A diagnostic render of the **unchanged** groom records its actually visible ribbon type and local drawing coordinates (`pilotStudy.hairIDs(1)`). These coordinates identify the hair region being checked; they do not provide correspondences on the reference artist's drawing.

    python -m reference.pilot.calibration.score_crown_pigment \
        /private/author-turnaround.webp /private/baseline-frames \
        /private/candidate-frames /private/baseline-hair-id-frames

The latest rest painting restores several muted blue-grey marks on the outer curtain where the baseline showed plain navy. At the original nominal 26° and 90° cameras the fraction of the observed region classified as light was 13.4%/17.4% in the artwork, 0%/0% before, and 18.0%/18.1% on the model. The front has fewer lit pixels than the drawing, and lowering a different side-lock mark improves the oblique and profile cameras at a small cost to its frontal height. These are comparisons of fixed visible colour windows, not changes to the 3D silhouette, proof of illumination, or an exact multiview reconstruction.
