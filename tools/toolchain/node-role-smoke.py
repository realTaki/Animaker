"""Maintenance check: actual generated Willow GLB, semantic head P/I, and native CPU masks."""
import argparse
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import platform
import struct
import subprocess


def sha(b):
    return hashlib.sha256(b).hexdigest()


def read_glb(path):
    raw = path.read_bytes()
    magic, version, size = struct.unpack_from("<4sII", raw)
    assert (magic, version, size) == (b"glTF", 2, len(raw))
    jn, kind = struct.unpack_from("<II", raw, 12)
    assert kind == 0x4E4F534A
    bn, kind = struct.unpack_from("<II", raw, 20 + jn)
    assert kind == 0x004E4942 and len(raw) == 28 + jn + bn
    return raw, json.loads(raw[20:20 + jn]), raw[28 + jn:]


def head_proxy(doc, buf, path):
    """Use exact exported head bind-space POSITION/indices, not an invented proxy shape."""
    nodes = [n for n in doc["nodes"] if n.get("name") == "Explicit low polygon head"]
    assert len(nodes) == 1
    head = nodes[0]
    assert not any(k in head for k in ("translation", "rotation", "scale", "matrix"))
    ps = doc["meshes"][head["mesh"]]["primitives"]
    assert len(ps) == 1 and ps[0].get("mode", 4) == 4
    prim = ps[0]
    new_buf, views, attrs = bytearray(), [], []
    sig = []
    for i in (prim["attributes"]["POSITION"], prim["indices"]):
        a = doc["accessors"][i]
        v = doc["bufferViews"][a["bufferView"]]
        assert v.get("buffer", 0) == 0
        assert a.get("byteOffset", 0) == 0 and "sparse" not in a
        width = {5126: 4, 5125: 4, 5123: 2, 5121: 1}[a["componentType"]]
        arity = {"SCALAR": 1, "VEC3": 3}[a["type"]]
        assert v.get("byteStride", width * arity) == width * arity
        start = v.get("byteOffset", 0)
        data = buf[start:start + a["count"] * width * arity]
        sig.append(sha(data))
        views.append({"buffer": 0, "byteOffset": len(new_buf), "byteLength": len(data)})
        new_buf.extend(data)
        new_buf.extend(b"\0" * (-len(new_buf) % 4))
        attrs.append(dict(a, bufferView=len(views)-1))
    assert attrs[0]["componentType"] == 5126 and attrs[0]["type"] == "VEC3"
    assert attrs[1]["count"] % 3 == 0
    d = {"asset": {"version": "2.0"}, "scene": 0, "scenes": [{"nodes": [0]}],
         "nodes": [{"name": "Willow exported bind-space head", "mesh": 0}],
         "meshes": [{"primitives": [{"attributes": {"POSITION": 0}, "indices": 1, "material": 0}]}],
         "materials": [{"name": "Mask", "pbrMetallicRoughness": {"baseColorFactor": [1,0,0,1], "metallicFactor": 0, "roughnessFactor": 1}, "emissiveFactor": [1,0,0], "doubleSided": False}],
         "accessors": attrs, "bufferViews": views, "buffers": [{"byteLength": len(new_buf)}]}
    j = json.dumps(d, separators=(",", ":")).encode()
    j += b" " * (-len(j) % 4)
    b = bytes(new_buf)
    path.write_bytes(struct.pack("<4sII", b"glTF", 2, 28 + len(j)+len(b)) + struct.pack("<II", len(j), 0x4E4F534A) + j + struct.pack("<II", len(b), 0x004E4942) + b)
    return {"position_sha256": sig[0], "index_sha256": sig[1], "vertices": attrs[0]["count"], "triangles": attrs[1]["count"]//3, "proxy_sha256": sha(path.read_bytes())}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--role", type=Path, required=True)
    p.add_argument("--cli", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    out = a.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    assets = out/"assets"
    assets.mkdir()
    raw, doc, buf = read_glb(a.role)
    head = head_proxy(doc, buf, assets/"willow-head.glb")
    scenes = []
    for yaw in (0,35,60,90,180,270,300,325):
        ang = math.radians(yaw)
        eye = (8*math.sin(ang),1.6,8*math.cos(ang))
        fov = math.degrees(2*math.atan(.49/16))
        script = out/f"view-{yaw:03d}.js"
        script.write_text(f"""const scene=new THREE.Scene();
const root=new THREE.Group();root.name='Actual Willow bind-space head';
root.userData.asset={{id:'willow-head',fit:'none',anchor:'origin'}};scene.add(root);
const camera=new THREE.PerspectiveCamera({fov},.8,.1,100);
camera.position.set({eye[0]},{eye[1]},{eye[2]});camera.lookAt(0,1.6,0);
scene.add(new THREE.HemisphereLight(0xffffff,0x222222,1));
""")
        scenes.append(script)
    mod=Path(__file__).resolve().parents[1]/"qa/native-contour-batch.py"
    spec=importlib.util.spec_from_file_location("native_contour_batch",mod)
    tool=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tool)
    renders=out/"renders"
    renders.mkdir()
    receipt=tool.render_batch(a.cli.resolve(),assets,scenes,renders,256,320,60)
    assert len(receipt["rows"])==8 and all(x["resolvedAssets"] for x in receipt["rows"])
    assert all(any(v["triangles"]==head["triangles"] for v in x["resolvedAssets"]) for x in receipt["rows"])
    from PIL import Image
    masks={}
    for row in receipt["rows"]:
        with Image.open(renders/row["png"]) as im:
            rgb=im.convert("RGB")
            masks[row["scene"]]={"png_sha256":row["pngSha256"],"pixel_sha256":sha(rgb.tobytes()),"size":list(rgb.size)}
    res={"node":subprocess.check_output(["node","--version"],text=True).strip(),
         "npm":subprocess.check_output(["npm","--version"],text=True).strip(),"architecture":platform.machine(),
         "glb_sha256":sha(raw),"json_sha256":sha(json.dumps(doc,sort_keys=True,separators=(",", ":")).encode()),
         "bin_sha256":sha(buf),"meshes":len(doc["meshes"]),"accessors":len(doc["accessors"]),
         "skins":len(doc["skins"]),"animations":len(doc["animations"]),"head":head,
         "native_cli_sha256":receipt["cliSha256"],"masks":masks,"native_total_seconds":receipt["totalSeconds"],
         "scope":"Actual public-source role export; exact stored bind-space head P/I; no inference of posed material/rig parity."}
    (out/"receipt.json").write_text(json.dumps(res,indent=2)+"\n")
    print(json.dumps(res,indent=2))


if __name__=="__main__":
    main()
