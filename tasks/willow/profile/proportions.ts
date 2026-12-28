/** Whole-character proportion measurements in 644 × 804 observed film frames.
 * Crown excludes the cowlick; chin is visible facial bottom, foot is the
 * lowest visible boot sole. Motion/tilt changes apparent height, so these
 * are noisy projected ratios, not an exact 3D anatomical scan. */
export const filmProportions=[
 {time:4.0,crown:232,chin:323,foot:776,uncertain:true},
 {time:4.5,crown:225,chin:323,foot:780,uncertain:false},
 {time:5.0,crown:215,chin:320,foot:756,uncertain:true},
 {time:5.5,crown:214,chin:320,foot:755,uncertain:true},
 {time:7.0,crown:216,chin:319,foot:775,uncertain:false},
 {time:11.5,crown:219,chin:324,foot:767,uncertain:true},
 {time:12.0,crown:216,chin:317,foot:768,uncertain:true},
 {time:12.5,crown:207,chin:317,foot:777,uncertain:true}
] as const;
/** R5 has an approximate geometric crown-to-foot/crown-to-chin ratio 6.6.
 * The more upright front source observations are about 5.4–5.7. Test
 * 1.18 and 1.24 uniform scales around the anatomical head join; choose
 * a film-driven 1.22 for the full-role candidate, not changing body rig. */
export const willowHeadProportion={headScale:1.22,neckPivotY:1.446,freeHairGain:.45};
