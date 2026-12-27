# Q3/e2 — Open cap/fringe radial domain and observation feasibility

**Status:** completed negative: reject both radial disk candidates; piecewise editable atlas is a proposal, not implemented/evaluated.

**Design.** One actual open-disk cap/fringe island, compare fixed versus variable radial hem at matched 16 controls, 865V/1680T, same initializer/masks/hole loss and optimization budget; six level fit and two elevated validation masks. Held isolation images/depth generated after candidates froze (angles previously known). Compare observed holes to true material boundaries and apparent contours, posterior census after candidate choice; keep source 3D target/center evaluation-only.

**Evidence.** Variable hem held IoU .81609→.81749, normalized RMS .05788→.06287 worse 8.6%; both fill 99.9947% of meaningful held holes. True-source multiple positive ray hits at chosen centers ~28.5–29.7%, inward triangle area and missing angular runs; center choice, parameterization and optimization budget remain potential confounds. Only five actual boundary edges show reliable hole-rim correspondence across views in posterior oracle census. Distinguish UV/index seams, apparent contours and physical strand boundaries. A new atlas fit requires real boundary information gate, matched mask+landmark comparison and fresh holdout.

**Source.** [Hair negative experiment and proposal](../../../references/hjt/hair-reconstruction-negative-method-note.md), SHA256 36b984403b6bf8d0a20ff5eacbdcdcbcd54d182b3e54fd157c4b604e122d688b in f6f4c2dd4283faa0ddb385e2614fb64d1cc38c46. Candidate/held/observability receipt fingerprints documented there. No extra atlas fit without independent observation gate.
