"""Capture one trusted, baked Blender snapshot. See references/qa-export-tools/checkpoints.md."""
import hashlib
import json
import shutil
import sys
from pathlib import Path

import bpy


def sha256(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def main(out, overwrite=False):
    scene = bpy.context.scene
    layer = bpy.context.view_layer
    r = scene.render
    camera = scene.camera
    if not bpy.data.filepath or not camera or len(scene.view_layers) != 1:
        raise ValueError("Supply a saved snapshot with one view layer and a camera")
    if camera.data.type not in {"PERSP", "ORTHO"}:
        raise ValueError("Use a perspective or orthographic camera")
    if not bpy.app.build_options.freestyle or r.use_multiview or r.use_border:
        raise ValueError("Use a Freestyle build and a single uncropped camera")
    objects = [o for o in layer.objects if not o.hide_render]
    meshes = [o for o in objects if o.type == "MESH"]
    if not meshes or any(o.modifiers or o.data.shape_keys for o in meshes):
        raise ValueError("Bake geometry and pose on a disposable mesh copy first")
    if any(o.is_instancer or o.type not in {"MESH", "LIGHT", "CAMERA", "EMPTY"} for o in objects):
        raise ValueError("Realize instances and convert other visible geometry first")
    if not any(len(o.data.polygons) for o in meshes):
        raise ValueError("No mesh faces to capture")

    if overwrite and out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    r.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.cycles.seed = 0
    scene.cycles.samples = 16
    scene.cycles.use_denoising = False
    r.use_compositing = r.use_sequencer = r.use_freestyle = False
    r.image_settings.file_format = "PNG"
    r.use_file_extension = True
    bpy.context.view_layer.update()
    projection = camera.calc_matrix_camera(
        bpy.context.evaluated_depsgraph_get(),
        x=r.resolution_x * r.resolution_percentage // 100,
        y=r.resolution_y * r.resolution_percentage // 100,
        scale_x=r.pixel_aspect_x, scale_y=r.pixel_aspect_y,
    )
    report = {
        "snapshot_sha256": sha256(Path(bpy.data.filepath)),
        "script_sha256": sha256(Path(__file__)),
        "blender": bpy.app.version_string,
        "frame": scene.frame_current,
        "camera": camera.name,
        "camera_world_rows": [list(row) for row in camera.matrix_world],
        "projection_rows": [list(row) for row in projection],
        "resolution_xy_percent": [r.resolution_x, r.resolution_y, r.resolution_percentage],
        "pixel_aspect_xy": [r.pixel_aspect_x, r.pixel_aspect_y],
        "mesh_counts": {
            o.name: {
                "vertices": len(o.data.vertices),
                "edges": len(o.data.edges),
                "polygons": len(o.data.polygons),
            }
            for o in meshes
        },
        "image_sha256": {},
    }

    def capture(name):
        path = out / (name + ".png")
        r.filepath = str(path)
        bpy.ops.render.render(write_still=True)
        report["image_sha256"][path.name] = sha256(path)

    layer.material_override = None
    capture("shaded")
    clay = bpy.data.materials.new("Neutral")
    clay.diffuse_color = (0.55, 0.55, 0.55, 1)
    layer.material_override = clay
    capture("neutral")

    # Mark actual mesh edges. A triangle wire shader adds diagonals to quad cages.
    for obj in meshes:
        for edge in obj.data.edges:
            edge.use_freestyle_mark = True
        obj.data.update()
    r.use_freestyle = layer.use_freestyle = True
    fs = layer.freestyle_settings
    fs.mode = "EDITOR"
    for old in list(fs.linesets):
        fs.linesets.remove(old)
    lines = fs.linesets.new("Visible mesh edges")
    lines.select_by_visibility = lines.select_by_edge_types = True
    lines.visibility = "VISIBLE"
    for key in ("silhouette", "border", "crease", "contour", "external_contour",
                "material_boundary", "ridge_valley", "suggestive_contour"):
        setattr(lines, "select_" + key, False)
    lines.select_edge_mark = True
    lines.linestyle.thickness = 1.25
    capture("wire")
    (out / "capture.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    args = sys.argv[sys.argv.index("--") + 1:]
    overwrite = "--overwrite" in args
    positional = [a for a in args if a != "--overwrite"]
    main(Path(positional[0]).resolve(), overwrite=overwrite)
