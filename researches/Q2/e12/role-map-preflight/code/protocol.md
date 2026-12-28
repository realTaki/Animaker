# Q2/e12 practical role map preflight: independent predicted-normal/depth consistency

Predeclared after authoring one genuine batch (eight raw files), before any numeric
registration, gradient or ordering scoring. Actual canonical inputs and source
digests in tasks/geometry-guidance-provenance.json at commit
71ef3e2231625b76001dd427e8bd2283b9e7f115. Three authored character references
(Pilot, Manju, Willow), each nominal front/oblique/profile. No source 3D truth;
the 9 pairs are diagnostic cases, not independent statistical replicates.
No new model, synthetic proxy, candidate fit, image generation, or reroll.

Fixed panel layout: equal thirds for the sheets; individual normal files for
Manju. Isotropic resize to fit centered 384x384 canvas (black outside), never
stretch aspect ratio or change source panel order. Exact source RGB crops
verified by provenance hash. Segment the source warm skin using fixed RGB
threshold R>125, R-G>7, R-B>12, G>65, with 3px closing, largest connected
component, hole fill; use the original RGB source eyes/nose/chin and manual
source-only rectangles for head extent and visible optical regions. Map foreground
is largest connected nonblack component (max-channel>24 for normals, grayscale
>12 for depth), close 3px, fill holes. Source clothing is excluded from skin
mask; evaluation is restricted to source chin row for head only, upper skull for
registration, plus source eye boxes (open iris and eyelid region). Exact masks
are imperfect observation derivatives, not segmentation truth. For every raw
map estimate only uniform scale and translation from upper-skull left/right
silhouette at rows from source skull top +6px to top+0.42*source upper skull
width. Fit bounded s=.65–1.55, translation ±115 px, initial scale from upper
width ratio, crown row and upper skull centers; use one fixed soft-L1
least-squares objective, no rotation, no shape warp. Compare source and aligned
map contour IoU in upper skull and the remaining head region through marked
chin; report raw and aligned. Fit ROI and evaluation ROI distinct; lower head
silhouette is not a new unseen image. Report fitted scales/translations and
percent head width/height, and registration sufficiency upper IoU>=.90/lower
IoU>=.85. Head/neck/garment region disagreement outside fixed comparison is
shown visually but not scored as skull pose error.

Check normal raw vector lengths (RGB/127.5−1), positive forward-facing
z, code-valid norm [.75,1.25], grayscale depth channel saturation/spread.
All measurements after similarity in source coordinates; exclude 4px boundary
buffer, source eye boxes dilated ±4px, source dark/colored pixels outside
filled skin (buffer 3px), and normal near-grazing nz<.30. For smooth region
compare observed ordered gradients of normalized depth (white near, screen
y down) against normals predicted gradient (-nx/nz, +ny/nz) using fixed
Gaussian sigma2, central gradients, finite common samples. Report median
angular agreement or sign, Pearson/Spearman, vector cosine; fit a single
positive scalar gauge separately per role from smooth samples pooled across
the three views, or mark nonpositive if orientation conflicts; report per-view
slope diagnostic and split top skull vs lower smooth skin; no per-view gauge
rescue. This is consistency between independently generated cues, not absolute
depth or true surface. Repeat on separately labeled optical-region common
visible pixels without smoothing across outer mask; source eye region is
not necessarily a physical discontinuity. Diagnostic edge numbers can be
high even if neither cue truthful. Check depth ordering of 1) source nose vs
adjacent near cheek when both marked and visible, 2) central forehead vs skull
lateral sampled points at same height in front only. Expect forward nose
and middle dome nearer, but use as heuristic only, source oblique/profile
feature visibility and shading are not depth truth. Report abstentions if
marked patches outside reliable region. Do not invent occluded markers.
Visual review: actual source + raw normal/depth mapped at source scale, upper
skull/remaining contour overlay, actual measured gradient scatter/angles.
Recommend map use only when registration and local normal consistency empirically
support it; no acceptance of end-to-end reconstruction or metric gauge. Existing
Manju authored native shape E10 actual held profile results as separate evidence
(the carrier is not truth), without running or scoring new candidate on these
source frames.
