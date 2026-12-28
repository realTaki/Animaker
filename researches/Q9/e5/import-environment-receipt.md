Initial actual Blender4.3.2 import-only of original R194 succeeded (preflight);
the stress derivative preserves all original mesh/node/skin/material definitions,
old accessors/views and binary payload exactly. Initial A-native actual import
failed before any export on mesh27 Torso, SCALAR versus VEC4 concatenate.
Installed Blender importer mesh.py custom attributes appends arrays in original
attribute order but iterates a Python set. Actual source has SCALAR
__SKINTONEUNCOVERED followed by VEC4 __DRAWING in Torso and Face. Fixed
PYTHONHASHSEED=0 chosen from the inspected names' ordering (not an output
geometry/metric). This is one deterministic infrastructure rerun, no source
GLB edit, not an extra export geometry arm. Record if the importer ignores seed
or still fails. Direct pristine export 5.x Action.slots incompatibility and
the declared one 4.3 export fallback remain separate.
