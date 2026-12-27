# Q3/e2 — Open cap/fringe single-valued radial disk baseline

**Status:** completed negative (subsequently solved by layered decomposition in [Q3/e4](../e4/README.md)).

**Design.** On Lumine's `1,702 T` main cap/fringe island, compare fixed-hem vs. variable-hem single-valued radial disk models (`16` controls, `865 V / 1,680 T`) using 6 level training masks and 2 elevated validation masks.

**Evidence.** Variable hem changed held IoU `0.81609 -> 0.81749` and worsened 3D RMS/H `0.05788 -> 0.06287` (`+8.6%`); both models filled `99.9947%` of held interior face-window holes. Source geometry inspection explained why: `~28.5–29.7%` of radial rays intersect multiple overlapping hair layers and `~20%` of surface area faces inward (nape lining), ruling out any single-valued outward radial graph.

**Source.** [Hair negative study](../../../references/hjt/hair-reconstruction-negative-method-note.md) (`36b984403b6bf8d0a20ff5eacbdcdcbcd54d182b3e54fd157c4b604e122d688b`).
