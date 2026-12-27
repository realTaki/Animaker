# Q2/e2 — Independent planar and curved thin optical layers

**Status:** completed positive on isolated optical components.

**Design.** On Lumine `10000007` (5 training masks, 11 held views), fit independent thin open surfaces (`base/fit/orthographic_patch.py`) for the two EyeStar decorations (3-param plane vs. 6-param quadratic) and two upper eyelid creases (3-param plane vs. 5-param cubic-X + linear-Y curve, matched `34 V / 32 T` per strip), excluding occluded pixels from background penalty.

**Evidence.**
- **EyeStar (plane)**: scene held coverage `96.52%`, IoU `0.9460`, common depth MAE `0.0297 mm`, directed nearest mean `0.0263 mm`.
- **Upper eyelid crease (curved vs. planar)**: scene held IoU `0.5884 -> 0.7755`, depth MAE `0.5016 -> 0.2375 mm`, nearest mean `0.3624 -> 0.0983 mm`, and strict host crossings `4/5 -> 0/0`.

**References.** [Optical patch results](../../../references/hjt/optical-patch-experiments.md) · [Crease follow-up](../../../references/hjt/crease-experiment.md) · [API docs](../../../base/fit/orthographic-patch.md) · observation fingerprint `d2889fbe99a9c62cee1a06af4065a968c7514abb6151fc531e33daf65240bae1`.
