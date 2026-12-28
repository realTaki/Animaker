# Q4/e5 — Actual semantic retopology and native deformations

Open the one current experiment.ipynb for actual head/edge-flow/mouth side-by-side and measured results.

**Strict 6/8 numeric, overall comparative FAIL, with meaningful local evidence.** Exact actual Pilot R194 head 8,954V/17,904T. Both original-sourced reduced meshes 2,240V/4,476T (75% head triangles removed), same closest-triangle source transfer of native skin, position/normal morph, colors and both UVs. A is ordinary Blender geometry-only QEM (geometry-adaptive, not spatially uniform). B is the existing artist-authored control connectivity sampled at original high-subdivision lineage IDs, not raw unsmoothed low-control coordinates or an automatic retopology algorithm. Exact original high directed indices and all original semantic loops reproduced from the original cage.

| Actual metric | A generic | B semantic |
|---|---:|---:|
| Complete direct original semantic cycles (strict nearest mapped edge proxy) | 0/47 | 47/47 |
| True native oral displacement field RMS | 0.4320 mm | 0.1354 mm |
| True source oral ring posed nearest RMS | 0.13851 mm | 0.11501 mm |
| Mean other semantic ring nearest RMS | 0.05768 mm | 0.11103 mm |
| Mean global bidirectional surface RMS | 0.05786 mm | 0.23802 mm |
| Worst sampled local rest-relative facet normal dot | -0.67662 | +0.46226 |

Both lower meshes and source are finite, closed, connected, oriented Euler2; zero strict head self pairs at neutral/full and selected oral strip versus full head at all seven native Lips_part samples. A still has actual local >90 degree facet rotation at late mouth morph. B preserves smoother and more coherent actual moving lips, while A better preserves global/peripheral shape. Both global/peripheral comparative gates fail. Same source-bound transfer also gives lower B mouth UV0/UV1/color RMS. Whole-head error is sub-mm absolute but substantial relative to QEM. Do not claim all semantic retopology or component decomposition wins.

Actual full native GLB retains original binary prefix, all other meshes/materials/nodes/images, seven native skins and 29 clip metadata, source head weights 100% one rigid joint. This is native mouth morph transfer, not a general articulated-weight test. Append-only study GLBs deliberately not optimized and are slightly larger files; 75% head triangle reduction is not file size reduction. Actual Blender stock glTF importer read back native mesh counts, Lips_part, 158 vertex groups and real armature, actual maximum motion within 0.04μm of raw GLB. All 18 fixed native-material CPU renders and true wire; A inner lip visibly distorted in movement, B closer to source. Original R194 art remains unaccepted.

## Native import and modular boundary caveat

Actual Blender 4.3.2 glTF importer had nondeterministic mixed-width custom attribute ValueError: append in input JSON order then enumerate unordered Python set. In Dot Cloud embedded Python ignored environment PYTHONHASHSEED=0 (observed distinct hashes across three starts). Installed mesh.py SHA809519d2…; no package or source/GLB modification. Final stock native importer selected first process whose actual set order matched source JSON before any import/appearance, after three precheck-only skips; all three actual frozen GLBs rendered in that same compatible interpreter. Initial unsupported OpenImageDenoise and source-only first-frame clipping were recorded; final all arms same 32 CPU samples without denoising, −2 EV exposure. Scientific mesh unchanged.

Exploratory after freeze, actual rest-world head vs unchanged native optical/ink assemblies strict cross totals source782/A665/B680. Different topology and preexisting layered contacts mean counts not new/old pair identities or collision-free joints. B actual scleral rim-wall count increases95→116; other counts often lower. No blink motion tested in this post-hoc probe. Use semantic actual openings/attachment bands to preserve local movement and geometric simplification outside; module integration still needs real shared boundary, physical next-band tangent/curvature, actual UV/skin/morph and cross-component pose contacts. No broad modular approach proof.

## Exact optional private replay

Python 3.12, NumPy/SciPy/Pillow, Blender 4.3.2 CPU. External exact R194 native source GLB SHA e43f7d2e9a521cab0f27e3834fe471696aeed376fa0d69545d2392a5c9d72775, existing historical authored source cage reference/pilot/profile/pilot-neutral-quads.json SHA 00778d8994c5ae32021b5f31111ce278234945dc72e6c8760c44b923a45e21a3 from historical R194 checkout (Q4/e1 documents source provenance), historical strict crossing gate SHA67459475126b63a0faef380e3437f00b0dd67541a7db2b31f9f82c8d0e06f36a. No original or candidate GLB/raw coordinate data or duplicate role cage committed, exact original source retained externally.

    python run.py --source /private/R194-native.glb --cage /private/original-R194/pilot-neutral-quads.json --strict-gate /private/strict_crossing_gate.py --workdir /private/new-q4e5-run --native-render --exploratory-contacts

Optional --prepare-only verifies exact original lineage/attribute source without reduction. Default runs actual reduction, GLB readback, source/motion BVH/physical checks and clay/wire. Optional --native-render uses bounded precheck, same actual stock consumer; --exploratory-contacts separate rest-module probe. Actual candidate SHA and numerical sample metrics checked in same runtime. Native rendering depends on consumer state and requires visual review; historical author judgment is not fresh approval. The notebook opens without external source.

## Prospective hybrid extension C (same experiment, after the original A/B result)

C predeclares exactly the original low quads touching any of the 47 named loops (1,394Q / 2,788T, 1,452 locked vertices, 114 shared boundary vertices/edges). Build an exact high exterior with common directed low boundary and one collapse-QEM pass outside locked vertices; a topology link/positive area/local orientation guard, no native morph/held objective. This is custom deterministic constrained plane-quadric removal, not magically spatially uniform or the exact Blender A simplifier. 2,475 legal edge collapses reach exactly 2,240V / 4,476T in 13.05s. Actual all nine native channel rows, both morph channels and directed protected faces are exactly B.

| Same actual metric | A generic | B semantic | C hybrid |
|---|---:|---:|---:|
| Original complete semantic cycles | 0/47 | 47/47 | 47/47 |
| Native mouth field RMS (mm) | .432045 | .135393 | .135393 |
| Posed oral ring RMS (mm) | .138510 | .115011 | .115011 |
| Other semantic RMS (mm) | .057684 | .111034 | .111034 |
| Global surface RMS (mm) | .057861 | .238023 | .158392 |
| Worst local relative normal dot | −.67662 | +.46226 | +.46226 |

New prospective hybrid goal passes all 4 items (protected patch exact and both local oral errors ≤110% of B, global ≤80% of B; actual global gain 33.46%). Original 8-item gates substituting C vs A remain 6/8, strict FAIL due global/other-semantics nonregression. Shared physical seam (114 true two-facet boundary edges) p95 dihedral B26.982°→C23.066°. Actual C tested local oral-versus-head at all seven mouth weights and whole head rest/full strict0, no degenerate triangles; broader assemblies, untested pose/sweep and cross-contact are not guaranteed. Native shader and armature readback actual same legacy version; C shows coherent moving mouth, no visible gross new tear, not user art approval. Actual C joint freeze5fb145f0… and result1f9d4c1c… retain historical exact private model digests. See current reader Notebook for one complete A/B/C actual comparison and charts.

### Supported modern Blender consumer, independently locked

Same frozen native source/A/B/C GLBs directly consumed by official Blender5.2.6 LTS, build7ff2de0bb2c1. No old mixed-custom-attribute hash-order workaround needed. Actual eight fixed native renders (neutral/front and mouth1) inspected under same material/light/geometry. All four native counts/keys/world bounds/materials/actual motion/158 vertex groups/armature match historical 4.3.2 readback exactly, same topology at pose. Separate modern receipt and normal screenshot demonstrate compatibility, not reoptimization or universal importer correctness. Historic same-version reduction and gate measurements remain unchanged.

Run current C extension in the completed exact A/B workdir (replay native poses requires prior `--native-render`):

    python run_hybrid.py --source /private/R194-native.glb --cage /private/original-R194/pilot-neutral-quads.json --strict-gate /private/strict_crossing_gate.py --ab-workdir /private/new-q4e5-run --native-render --modern-blender /path/to/blender-5.2.6/blender

`--verify-inputs-only` was independently executed by the author against the existing historical A/B directory and checks exact same A/B model bytes, source provenance and C source locks without refitting. In a fresh A/B replay with identical native model bytes, the wrapper substitutes only the fresh A/B receipt SHA, recording original/new digest. Original protocol and historical source remain frozen. The wrapper checks C actual native GLB digest and same-version numerical receipts; the complete historical scientific run was executed by the original drivers, not rerun merely for transfer.
