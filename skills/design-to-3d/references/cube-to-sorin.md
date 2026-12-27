# Reading a modeling timelapse

[Cube to Sorin, posted by @toyxyz3 on X](https://x.com/toyxyz3/status/2136214228696719781) · [1080 × 1080 rendition](https://video.twimg.com/amplify_video/2136213825175396353/vid/avc1/1080x1080/rHZdb1DPDZlpuCu7.mp4?tag=29)

Use this as process evidence. The subject changes shape, the camera moves, and wipes reveal successive layers. Do **not** register this as a 360° scan or use its frames as held-out views of another asset. No source mesh, code, weight data or redistribution rights are assumed. Keep the media and extracts outside Git. Animaker retains Andrew DiZenzo's MIT notice for anime-pilot in the repository LICENSE. That attribution does not license the video.

## Locate the observations

The reviewed file is a silent H.264 stream, 12,108,634 bytes, SHA-256 `e2703415634acb2347693a2217bcb6cc5eb36755e50ae1c2a079d53b9b91b8aa`. FFprobe and FFmpeg 7.1.5 gave 900 frames in 30 seconds. Review covered every frame in numbered contact sheets, then original-resolution frames and crops at transitions. No native video reader was available. For this copy, frame **f** is zero-based and presentation time is **f / 30 seconds**. The times below are rounded viewing cues. A label can lead the picture. At f390 the feet label is already over a hand.

To repeat locally with an authorized copy, set `CLIP` and run in a fresh private output directory. Check timestamps again for any other encode.

```sh
ffprobe -v error -show_entries stream=codec_name,width,height,avg_frame_rate,nb_frames,duration,start_time "$CLIP"
ffprobe -v error -select_streams v:0 -show_entries frame=best_effort_timestamp_time -of csv=p=0 "$CLIP" > times.csv
ffmpeg -v error -i "$CLIP" -map 0:v:0 -fps_mode passthrough -start_number 0 frame-%04d.png
```

## Read across the cuts

The left columns distinguish what is visible from what is **labeled** or counted on screen. The last column proposes experiments on an independent asset. Counts are neither measurements of the source files nor production budgets.

| Seconds · frames | Image and labels | Experiment to run |
|---|---|---|
| 0–2.03 · 0–61 | A box (8 vertices, 6 faces) stretches. Cut labels progress through center (19), side and eye (26), brow/cheek/jaw (35), temples/back (44), nose/mouth (54). At 54, oblique lower bands kink at the midline under a broad cranium (146/144). | Save the block with its depth and section landmarks. A level grid across the face still lacks openings. |
| 2.07–2.47 · 62–74 | First density increase (578/576). The row over each cheek dips near the bridge. At 72, large cells still span the future sockets. | Inspect profile, jaw taper and cranial mass separately from feature topology. |
| 2.50–3.53 · 75–106 | Rings appear around both eyes and the narrow mouth. Earlier grid remains visible through them at 83. At 94 one eye still shows a patch. By 104 there are two dark apertures, tight inner bands widening into brow and cheek, narrow vertical bridge columns, a turn under the nose and a radial spread below the lip into the chin. A rim and fan-like edges appear at the ear. Neck rows flare at the base. Counters at 104 read 1,708/1,748. | Treat the reveal as edited. Prove the old sheet is removed, the loops connect and the corner vertices actually move. |
| 3.57–4.27 · 107–128 | A denser wire (6,914/6,794) retains orbital arcs, a fine mouth slit, ear rim and pointed jaw with a softened tip. Compare 104 and 117. The head turns. | Compare coarse and refined snapshots again in one **fixed** camera. Neither a particular subdivision scheme nor all-quad connectivity follows from the counters. |
| 4.30–5.97 · 129–179 | Labels identify eye white, iris/pupil, catchlight, upper and lower lashes, lid fold, brows, inner mouth and ear lines. Radial eye patches at 134, nested iris rings at 140 and a raised lash band at 146 precede the color wipe at 165–179. | Isolate skin, optical parts and ink. A smiling line cannot establish cavity depth, globe shape or blink behavior. |
| 6.00–9.57 · 180–287 | Scalp, inner layer, outer sections and hair shading. See the lock observations below. | Validate each physical lock before linework. |
| 9.60–11.63 · 288–349 | Another box at the neck. Labeled extrusion runs through collar and shoulders, chest, ribs, waist, hips and seat. Arms branch at 308, then elbows, forearms, wrists, palms and a single finger block at 320. Thighs split at 323, then knees, calves, ankles, heels and feet. Subdivision labels at 343 and 347. | Keep the coarse shoulder and pelvic junctions. Inspect silhouettes and stance before smoothing. |
| 11.67–14.17 · 350–425 | Rows arc around the neckline and shoulder, redirect at the groin and tighten at joints (370–371). The wrist narrows, thumb branches and finger channels separate (374–390). Caption specifies four fingers and a thumb. Digits overlap in projection. Dense ankles, heel, instep and distinct toes at 400. Pullback shows a proportion change. | Verify webbing, knuckles, sole contact and bends independently. A near edge-on hand cannot certify all digits. |
| 14.20–17.33 · 426–520 | Tights stop high on thighs. Mock neck, knit front and sleeves appear before shorts and vest. At 487 an armhole edge is visible. By 517 a turned collar frames a V with zipper strips and a center closure. The caption describes close fit. | Section each boundary. Loose garments need their own ease and motion tests. |
| 17.37–19.67 · 521–590 | Sole, upper, sole line, tongue, crossing laces (546), belt loops, belt, buckle, pouch with flap and stud (571), watch strap/case/dial/hands, glass pin and ginkgo clip. The thickness claim is a caption. | Inspect sidewalls, attachment and draw order from below and behind. |
| 19.70–22.27 · 591–668 | Wire gives way to gray then color. Captions mention textures, two tones and outline. In the SDF face-shadow segment, compare 639, 647 and 657. The light indicator moves, shadow crosses the nose and switches cheeks, leaving a lighter island under the shaded eye. | Test light and view independently. Pixels do not reveal map channels, threshold math or the outline technique. |
| 22.30–24.77 · 669–743 | Skeleton overlay builds from the trunk out to limbs, digits and head-side controls (695), then an arm bends into a wave and the overlay fades. | Compare shoulder, elbow, sleeve, cuff and finger motion with and without the overlay. |
| 24.80–29.97 · 744–899 | Open palm and opposite hand near hip (766), both hands behind the torso with eyes closed (821), then two fingers raised and a wink (850). At 899, knit lines bend around the elbow. End card reports 64,319 vertices, 62,660 faces, 55 bones and 16 expression keys. | Check rear contacts and in-between poses. Occluded hands, weights, simulated motion and exported morphs remain unverified. |

## Follow the hair from the part to the exposed ends

- **6.00–6.27 s (180–188)**. A close gridded cap terminates along the forehead and steps down toward the ear. This is a distinct visible stage before locks.
- **6.30–6.83 s (189–205)**. The label says **26 inner strands**. Narrow starts near the crown lift over the cap (190–193). Rear strips arc away from it and bend inward to staggered nape points (195–202). Broader oblique panels spread toward the temples, leaving the center forehead exposed (205).
- **6.87–7.53 s (206–226)**. The label changes to **28 outer strands**. Longitudinal lines fan from a small part area. A wide curved center fringe settles into an offset point near the eye line. A narrower neighbor ends higher. A sliver emerges on the other side of the center lock (217–222). Two divergent points and wider curved panels toward the temples frame triangular forehead gaps (222–226). Compare the jagged reveal at 211 with the settled edges at 225 before tracing a tip.
- **7.57–8.13 s (227–244)**. A broad side lock sweeps forward and hooks toward the cheek (231–234). Behind it a slimmer, straighter section grows from a blunt reveal to a sharp point below the jaw (234–239). A shorter wedge overlaps its upper end (241–244). Profile at 240 separates their ending heights and depth.
- **8.17–8.93 s (245–268)**. A lock drops across the exposed ear edge (246–249). Outer panels successively cover the coarse rear grid. Rounded sections overlap, narrow slivers show between them, and the tips curl under at unequal heights (252, 259, 265). The caption describes individual smooth ribbons.
- **8.97–9.57 s (269–287)**. The profile retains gaps at the nape. The long front point stays in wire after the cheek hook has taken color (279–282). A broken highlight band spans several locks and only some wire boundaries become ink lines. Trace the geometry before using the shaded pass to assign marks.

These are distinguishable groups and visible tips. Occluded roots, the far side, exact individual correspondence across all 54 labeled strands, cross-section closure, spline type and attachment method cannot be recovered reliably. Leave missing observations unknown. For a new model use the [per-lock construction and inspection procedure](topology-and-deformation.md#hair-and-other-layered-strips).
