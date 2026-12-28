import {applyStudyPose,authorPose,cameraReceipt} from '../calibration/author-camera';
import {reseatNasalInk} from '../model/nasal-rest';
import {removeWitnessInk} from '../model/oral-rest';
import {paintEarMaterial} from '../drawing/ear-paint';
import {bindNape,napeProgram} from '../drawing/nape-field';
import {combinedPilotHead} from '../model/editable-head';
import {bindRigidPart} from "../../../base/model/rigid-part";
import {pilotFixedEyes,pilotFaceSkin} from "../model/fixed-optics";
import { makeContourGuide, type ContourGuide } from "../../../base/drawing/face-shape";
import * as T from "three";
import { makeTurnGuide, type TurnKey } from "../../../base/drawing/turn-guide";
import { readyTextures } from "./compat";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";
import bake from "../model/pilot";

import { paintPilot } from "../drawing/look";
import { Knees } from "../motion/knees";
import { Springs } from "../../../base/motion/springs";
import { updateToon } from "../drawing/toon";
import { KEY } from "../../../base/drawing/light";

type Variant = "classic" | "refined";
type Style = "ink" | "sculpt";
const el = <E extends HTMLElement = HTMLElement>(id: string) => document.getElementById(id) as E;
async function start() {
    const renderer = new T.WebGLRenderer({ antialias: true, stencil:true, preserveDrawingBuffer: true });
    renderer.setPixelRatio(Math.min(devicePixelRatio, 1.5));
    renderer.setSize(innerWidth, innerHeight);
    el("view").append(renderer.domElement);
    const scene = new T.Scene();
    scene.background = new T.Color(0xd5d7df);
    const key = new T.DirectionalLight(0xfff8f2, 2.2);
    key.position.copy(KEY).multiplyScalar(6);
    scene.add(key, new T.HemisphereLight(0xf5f5ff, 0x807c8b, 1.2));
    // A repeatable, undistorted orthographic measurement camera independent of viewport.

    const query=new URLSearchParams(location.search), study=query.has("plate"), bustStudy=study&&query.has("bust");
    // Plain file/resource URLs must open the accepted, portable fixed model.
    // Old calibration scripts explicitly requested a plate without a cage.
    const editable=!query.has("legacy") && (query.has("cage") || !study);
    const ar=innerWidth/innerHeight, span=bustStudy?.81:0.340;
    const camera = study ? new T.OrthographicCamera(-span*ar/2,span*ar/2,span/2,-span/2,0.01,100) : new T.PerspectiveCamera(28,ar,0.01,100);
    const orbit = new OrbitControls(camera, renderer.domElement);
    orbit.enableDamping = false;
    orbit.minDistance = 0.23;
    orbit.maxDistance = 8;
    const { root, animations } = await bake();
    scene.add(root);
    root.updateMatrixWorld(true);
    const painted = paintPilot(root);
    if(new URLSearchParams(location.search).has("basis")) {painted.draw.fitted.influence.value=painted.draw.hairFitted.influence.value=0;painted.draw.uBrowRepair.value=0;}
    let groomVisible=true,skinVisible=true,isolatedOptics=false,bare=false,probedShade=painted.draw.uFringeShade.value;
    let guide: ReturnType<typeof makeTurnGuide> | null = null;
    const mesh=painted.parts.face as T.SkinnedMesh,outline=painted.faceOutline;
    const surface = mesh.geometry;
    // Only the supplementary nasal-outer rim is filtered. The normal
    // eyelid/ear folds keep their authored strokes across the skin.
    const outerRim=outline.children.find(o=>o.userData.physicalOuterRim) as T.Mesh|undefined;
    let forcedBlink:number|null=null;let expressionLip=0;
    let orbitControl:0|1|2=0,eyeStudy:ReturnType<typeof pilotFixedEyes>|null=null,socket:T.BufferGeometry|null=null;
    // NPR shaders use a custom skinning pipeline. Apply the same portable
    // morph to this *preview instance only*, including both ink silhouettes.
    // The exported model keeps its native glTF morph targets.
    let applyLip:((q:number)=>void)|undefined;
    function prepareLip(g:T.BufferGeometry){
      const targets=['position','normal'].flatMap(k=>{
        const a=g.getAttribute(k) as T.BufferAttribute,key=g.morphAttributes[k]?.[0];
        if(!key)return [];
        const rest=Float32Array.from(a.array as ArrayLike<number>),delta=Float32Array.from(key.array,(v,i)=>v-(g.morphTargetsRelative?0:rest[i]));
        return [{a,rest,delta,changed:delta.reduce<number[]>((out,v,i)=>{if(v!==0)out.push(i);return out;},[])}];});
      g.morphAttributes={};let last=-1;
      return(q:number)=>{if(q===last)return;last=q;for(const {a,rest,delta,changed} of targets){
        for(const i of changed)a.array[i]=rest[i]+q*delta[i];a.needsUpdate=true;}};
    }
    function geometryMode(n:number){orbitControl=n===2?2:n===1?1:0;painted.face.staticStudy.value=orbitControl;
      if(n===2&&!eyeStudy){eyeStudy=pilotFixedEyes();const physical=eyeStudy.carve(surface,pilotFaceSkin);socket=editable?combinedPilotHead(physical):physical;if(editable){reseatNasalInk(eyeStudy.group,socket);removeWitnessInk(eyeStudy.group);bindNape(socket,true);applyLip=prepareLip(socket);}else applyLip=prepareLip(socket);// Authoring positions are inverse-bind coordinates. Parenting on
       // the currently scaled skull with attach() would cancel the character's
       // 1.12 head scale, shifting the globes down and under the real sockets.
       bindRigidPart(eyeStudy.group,mesh,painted.parts.head as T.Bone);}
      if(eyeStudy){eyeStudy.group.visible=n===2;eyeStudy.partIDs(painted.draw.uSemantic.value>.5);}el<HTMLSelectElement>("geometry-mode").value=String(orbitControl);
    }
    const colors=surface.getAttribute("color"),neutralTone=surface.getAttribute("skinToneUncovered"),dressedTone=Array.from({length:colors.count},(_,i)=>colors.getW(i));
    const torso=root.getObjectByName('Torso') as T.SkinnedMesh|undefined,tc=torso?.geometry.getAttribute('color'),tu=torso?.geometry.getAttribute('skinToneUncovered'),td=tc?Array.from({length:tc.count},(_,i)=>tc.getW(i)):[];
    function headLayer(uncovered:boolean){
       if(tc&&tu&&bare!==uncovered){for(let i=0;i<tc.count;i++)tc.setW(i,uncovered?tu.getX(i):td[i]);tc.needsUpdate=true;}
       if(neutralTone&&bare!==uncovered){for(let i=0;i<colors.count;i++)colors.setW(i,uncovered?neutralTone.getX(i):dressedTone[i]);colors.needsUpdate=true;}
       if(socket?.userData.editablePreview){const dst=socket.getAttribute('color'),raw=socket.getAttribute('skinToneUncovered');if(!socket.userData.dressed)socket.userData.dressed=Float32Array.from({length:dst.count},(_,i)=>dst.getW(i));for(let i=0;i<dst.count;i++)dst.setW(i,uncovered&&raw?raw.getX(i):socket.userData.dressed[i]);dst.needsUpdate=true;}
       else if(socket&&socket!==surface){const dst=socket.getAttribute("color"),raw=socket.getAttribute("skinToneUncovered");
          for(let i=0;i<dst.count;i++){if(i<colors.count)dst.setW(i,colors.getW(i));else if(uncovered&&raw)dst.setW(i,raw.getX(i));}dst.needsUpdate=true;}
       bare=uncovered;painted.parts.hair.visible=painted.hairOutline.visible=groomVisible&&!bare;
       if(painted.parts.undercoat)painted.parts.undercoat.visible=!bare;
       if(painted.undercoatOutline)painted.undercoatOutline.visible=!bare;
       painted.draw.uFringeShade.value=bare?0:probedShade;
    }

    if(editable){geometryMode(2);bindNape(surface,true);paintEarMaterial(mesh.material as T.ShaderMaterial);napeProgram(mesh.material as T.ShaderMaterial);if(torso){bindNape(torso.geometry,false);napeProgram(torso.material as T.ShaderMaterial);}}
    let contour: ReturnType<typeof makeContourGuide> | null = null;
    const inkSkin = mesh.material;
    // Recompute actual geometric normals, without the authored anime lighting normals.
    const form = surface.clone();
    form.computeVertexNormals();
    const porcelain = new T.MeshStandardMaterial({ color: 0xe4d9d1, roughness: 0.84 });
    const keySculpt = new T.DirectionalLight(0xfff3dd, 2.1);
    keySculpt.position.set(-3, 4, 3);
    scene.add(keySculpt);
    let variant: Variant = "refined",
        style: Style = "ink",
        wide = false;
    const initialHead = new T.Box3().setFromObject(mesh, true).getCenter(new T.Vector3());
    const targets = [initialHead, new T.Vector3(0, 0.89, 0)];
    const mixer = new T.AnimationMixer(root);
    const knees = new Knees(root);
    const bone = (n: string) => {
        const b = root.getObjectByName(n);
        if (!b) throw Error("Missing joint: " + n);
        return b;
    };
    const chains = (prefix: string) => {
        const out: string[] = [];
        root.traverse((o) => {
            if (o instanceof T.Bone && o.name.startsWith(prefix) && o.name.endsWith("_0"))
                out.push(o.name.slice(0, -2));
        });
        return out;
    };
    const limb = (a: string, b: string, r: number, tip: number) => ({ a: bone(a), b: bone(b), r, tip });
    const locks = ["hair7", "hair8"];
    const springs = new Springs(
        root,
        [
            {
                chains: chains("coat"),
                stiff: 15,
                loose: 9,
                damping: 0.5,
                air: 1.15,
                inertia: 0.29,
                weight: 5,
                limit: 0.19,
                clear: 0.026,
                open: true,
                inside: [
                    limb("thigh_l", "calf_l", 0.08, 0.062),
                    limb("thigh_r", "calf_r", 0.08, 0.062),
                    limb("calf_l", "foot_l", 0.066, 0.059),
                    limb("calf_r", "foot_r", 0.066, 0.059),
                ],
            },
            {
                chains: chains("hair").filter((n) => !locks.includes(n)),
                stiff: 17,
                loose: 9,
                damping: 0.6,
                air: 1.35,
                inertia: 0.32,
                weight: 18,
                limit: 0.26,
                guide: { depth: [-0.142, -0.196, -0.176, -0.148] },
            },
            {
                chains: locks,
                stiff: 25,
                loose: 15,
                damping: 0.68,
                air: 0.78,
                inertia: 0.15,
                weight: 6,
                limit: 0.19,
                lies: {
                    on: bone("Torso") as T.Mesh,
                    hold: [0.15, 0.7, 1, 1],
                    loose: [0.014, 0.008, 0.006, 0.006],
                    aside: [0.03, 0.022, 0.018, 0.018],
                },
            },
        ],
        bone("spine_03"),
    );
    const pelvis = bone("pelvis"),
        motion = el<HTMLSelectElement>("motion");
    for (const c of animations) motion.add(new Option(c.name, c.name));
    const rest = new Map<T.Object3D, [T.Vector3, T.Quaternion, T.Vector3]>();
    root.traverse((o) => {
        if (o instanceof T.Bone) rest.set(o, [o.position.clone(), o.quaternion.clone(), o.scale.clone()]);
    });
    motion.onchange = () => {
        mixer.stopAllAction();
        for (const [o, [p, q, s]] of rest) {
            o.position.copy(p);
            o.quaternion.copy(q);
            o.scale.copy(s);
        }
        if (motion.value) {
            const clip = animations.find((c) => c.name === motion.value);
            if (clip) mixer.clipAction(clip).play();
        }
        root.updateMatrixWorld(true);
        draw(0);
    };
    function apply(v: Variant, mode: Style) {
        variant = v;
        style = mode;
        const ink = mode === "ink";
        if(eyeStudy)eyeStudy.group.visible=ink&&(skinVisible||isolatedOptics)&&orbitControl===2;
        for (const o of root.children) if (o instanceof T.Mesh) o.visible = ink || o === mesh;
        if(ink)headLayer(bare);
        keySculpt.visible = !ink;
        key.intensity = ink ? 2.2 : 0.35;
        (inkSkin as T.ShaderMaterial).uniforms.uFaceProjection.value = v === "refined" ? 1 : 0;
        mesh.geometry = ink ? surface : form;
        mesh.material = ink ? inkSkin : porcelain;
        outline.geometry = surface;
        el<HTMLSelectElement>("style").value = mode;
        for (const name of ["classic", "refined"]) el(name).setAttribute("aria-pressed", String(name === v));
    }
    function preset(yaw: number, full = wide, pitch = 0) {
        wide = full;
        const r = T.MathUtils.degToRad(yaw),e=T.MathUtils.degToRad(pitch);
        const d = study ? 5 : (wide ? 4.45 : 0.69) / Math.min(1, innerWidth/innerHeight);
        orbit.target.copy(targets[wide ? 1 : 0]);
        if (study) { bone("Head").getWorldPosition(orbit.target); orbit.target.y+=bustStudy?-.07:.108; }
        camera.position.copy(orbit.target).add(new T.Vector3(d*Math.sin(r)*Math.cos(e),d*Math.sin(e),d*Math.cos(r)*Math.cos(e)));
        orbit.update();
        el("frame").textContent = wide ? "Face study" : "Full body";
    }
    let elapsed = 0,
        previous = performance.now(),
        dirty = true;
    function draw(dt: number) {
        if (motion.value) {
            elapsed += dt;
            mixer.update(dt);
            root.updateMatrixWorld(true);
            knees.update();
            springs.update(pelvis.getWorldPosition(new T.Vector3()), new T.Vector3(), 0, elapsed, dt);
        }
        root.updateMatrixWorld(true);
        painted.face.update(camera, motion.value ? dt : 0);
        if(orbitControl===2)eyeStudy?.setBlink(forcedBlink??painted.face.uniforms.uClosed.value);
        if (style === "ink") {
            const yaw = Math.sign(painted.face.uniforms.uSlant.value.x) * painted.face.yawDegrees;
            mesh.geometry = outline.geometry = orbitControl===2&&socket?socket:orbitControl===1?surface:contour && variant === "refined" ? contour.geometryAt(yaw) : surface;
            if(orbitControl===2)applyLip?.(expressionLip);
            if(outerRim){outerRim.geometry=outline.geometry;outerRim.visible=orbitControl>0&&style==="ink";}
        }
        if (guide) {
            const { near, far } = guide(painted.face.yawDegrees);
            painted.face.nearDrawing.value.set(near.x, near.y, near.width, near.height);
            painted.face.farDrawing.value.set(far.x, far.y, far.width, far.height);
        }
        updateToon(camera,renderer.domElement.height,painted.face.uniforms.uMiddle.value);
        renderer.render(scene, camera);
        dirty = false;
    }
    orbit.addEventListener("change", () => {
        dirty = true;
    });
    const refresh = () => {
        apply(variant, style);
        draw(0);
    };
    for (const name of ["classic", "refined"] as const)
        el(name).onclick = () => {
            variant = name;
            refresh();
        };
    el<HTMLSelectElement>("style").onchange = (e) => {
        style = (e.target as HTMLSelectElement).value as Style;
        refresh();
    };
    const yaw = el<HTMLSelectElement>("yaw");
    yaw.onchange = () => {
        preset(parseFloat(yaw.value));
        draw(0);
    };
    el("frame").onclick = () => {
        preset(T.MathUtils.radToDeg(orbit.getAzimuthalAngle()), !wide);
        draw(0);
    };
    onresize = () => {
        renderer.setSize(innerWidth, innerHeight);
        if (camera instanceof T.PerspectiveCamera) camera.aspect=innerWidth/innerHeight;
        else { camera.left=-span*innerWidth/innerHeight/2; camera.right=-camera.left; }
        camera.updateProjectionMatrix();
        dirty = true;
    };
    await readyTextures();
    apply("refined", "ink");
    preset(45);
    draw(0);
    const tick = (now: number) => {
        const dt = Math.min(0.05, (now - previous) / 1000);
        previous = now;
        if (dirty || motion.value) draw(dt);
        requestAnimationFrame(tick);
    };
    requestAnimationFrame(tick);
    el<HTMLSelectElement>("geometry-mode").onchange=e=>{geometryMode(Number((e.target as HTMLSelectElement).value));dirty=true;};
    el<HTMLInputElement>("bare-head").onchange=(e)=>{headLayer((e.target as HTMLInputElement).checked);dirty=true;};
    el("loading").remove();
    el("status").textContent = "Drag to orbit · scroll to zoom";
    // Deterministic test/inspection entry: rest pose and fixed lens for both versions.
    Object.assign(window, {
        pilotStudy: {
            currentCamera(){return cameraReceipt(camera,renderer.domElement.width,renderer.domElement.height);},
            captureAuthor(yaw:number) {
                const p=authorPose(yaw);
                return this.capture(yaw,"refined","ink",false,true,p.pitch,p.roll);
            },
            geometryMode(n:number){geometryMode(n);dirty=true;},
            // Diagnostic switch: isolate neutral head/neck lighting from the
            // character rest-space shadow field, without changing the mesh.
            napeField(on:boolean){for(const actor of [mesh,torso]){const u=(actor?.material as T.ShaderMaterial)?.uniforms?.uNapeEnabled;if(u)u.value=Number(on);}dirty=true;},
            detachGlobes(on:boolean){if(eyeStudy)eyeStudy.group.traverse(o=>{if(o instanceof T.Mesh && o.userData.side)o.visible=!on;});dirty=true;},
            lipPart(q:number){expressionLip=Math.max(0,Math.min(1,q));dirty=true;},
            bareHead(on:boolean){headLayer(on);dirty=true;},
            probe(groom:boolean,surface:number,shade:boolean,repair:boolean){groomVisible=groom;painted.draw.uBrowProbe.value=Number(surface);probedShade=shade?1:0;painted.draw.uFringeShade.value=bare?0:probedShade;painted.draw.uBrowRepair.value=repair?1:0;dirty=true;},
            blinkAmount(q:number|null){forcedBlink=q;dirty=true;},
            skinVisible(on:boolean,inspectOptics=false){skinVisible=on;isolatedOptics=inspectOptics;dirty=true;},
            hairIDs(on:boolean|number){painted.draw.uGroomID.value=Number(on);dirty=true;},
            semantic(on:boolean){painted.draw.uSemantic.value=on?1:0;eyeStudy?.partIDs(on);dirty=true;},
            headYaw(a:number){
                const h=painted.parts.head,restQ=rest.get(h)![1];
                const parent=h.parent!.getWorldQuaternion(new T.Quaternion()),rot=new T.Quaternion().setFromAxisAngle(new T.Vector3(0,1,0),T.MathUtils.degToRad(a));
                h.quaternion.copy(parent.clone().invert().multiply(rot).multiply(parent).multiply(restQ));
                root.updateMatrixWorld(true);dirty=true;
            },
            setContourGuide(spec: ContourGuide | null) {
                const next = spec ? makeContourGuide(surface, spec) : null;
                contour?.dispose();
                contour = next;
                if (style === "ink") mesh.geometry = outline.geometry = surface;
                dirty = true;
            },
            setTurnGuide(keys: TurnKey[], eyeWidthMm: number) {
                guide = keys.length ? makeTurnGuide(keys, eyeWidthMm) : null;
                painted.face.nearDrawing.value.set(0, 0, 1, 1);
                painted.face.farDrawing.value.set(0, 0, 1, 1);
                dirty = true;
            },
            capture(yaw: number, v: Variant, mode: Style, full = false, withInk = true, pitch = 0, roll = 0) {
                if (motion.value) throw Error("Select the rest pose before a comparison");
                apply(v, mode);
                preset(yaw, full,pitch);
                // Calibration rotates the *camera*. Character and ink geometry stay fixed.
                if(study)applyStudyPose(camera,orbit.target,{yaw,pitch,roll});
                else if(roll)camera.rotateZ(T.MathUtils.degToRad(roll));
                if(mode==="ink")headLayer(bare);
                mesh.visible=skinVisible;outline.visible = mode === "ink" && withInk && skinVisible;
                draw(0);
                return renderer.domElement.toDataURL("image/png");
            },
            outline(visible:boolean) { outline.visible=visible; draw(0); },
            stats: {
                bones: rest.size,
                clips: animations.length,
                center: initialHead.toArray(),
                meshes: painted.meshes.length,
            },
        },
    });
}
start().catch((e) => {
    console.error(e);
    el("loading").textContent = String(e);
    el("status").textContent = "Unable to start WebGL2";
});
