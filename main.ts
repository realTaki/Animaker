import { AnimationAction, AnimationClip, AnimationMixer, Bone, Color, DirectionalLight, Fog, HemisphereLight, Mesh, MeshStandardMaterial, Object3D, PCFShadowMap, PerspectiveCamera, PlaneGeometry, Vector3 } from "three";
import { assets, input, renderer, scene } from "clay";
import { GAITS, Gait } from "./reference/pilot/motion/gaits";
import { Knees } from "./reference/pilot/motion/knees";
import { paintPilot } from "./reference/pilot/drawing/look";
import { Limb, Springs } from "./base/motion/springs";
import { updateToon } from "./reference/pilot/drawing/toon";
import { KEY } from "./base/drawing/light";

/** The pilot on the spot: left and right arrows change her pace, dragging turns the view. */

scene.background = new Color(0xc6c9d0);
scene.fog = new Fog(0xc6c9d0, 6, 26);
renderer.shadowMap.enabled = true; renderer.shadowMap.type = PCFShadowMap;
const sun = new DirectionalLight(0xffffff, 2.2);
sun.position.copy(KEY).multiplyScalar(8); sun.castShadow = true;
sun.shadow.mapSize.set(2048, 2048); sun.shadow.bias = -0.0004; sun.shadow.normalBias = 0.02; sun.shadow.radius = 6;
sun.shadow.camera.left = -2; sun.shadow.camera.right = 2; sun.shadow.camera.top = 2; sun.shadow.camera.bottom = -2;
scene.add(sun); scene.add(new HemisphereLight(0xffffff, 0x8a8a90, 1.2));
const floor = new Mesh(new PlaneGeometry(200, 200), new MeshStandardMaterial({ color: 0xb4b7bf, roughness: 1 }));
floor.rotation.x = -Math.PI / 2; floor.receiveShadow = true; scene.add(floor);
const camera = new PerspectiveCamera(28, window.innerWidth / window.innerHeight, 0.05, 200);
scene.add(camera); renderer.camera = camera;

const source = assets.gltf("assets/models/pilot.glb"), model = source.scene;
scene.add(model);
function bone(name: string): Object3D { const o = model.getObjectByName(name); if (o === undefined || o === null) { throw new Error("no " + name); } return o; }
function limb(a: string, b: string, r: number, tip: number): Limb { return { a: bone(a), b: bone(b), r, tip }; }
/** The chains of bones whose names start with `name`. */
function chains(name: string): string[] {
    const out: string[] = [];
    model.traverse((o: Object3D): void => { if (o instanceof Bone && o.name.startsWith(name) && o.name.endsWith("_0")) { out.push(o.name.slice(0, -2)); } });
    return out;
}

// These have to see her as she was built, before any clip has moved her.
const { face } = paintPilot(model), knees = new Knees(model), locks = ["hair7", "hair8"];
const springs = new Springs(model, [
    { chains: chains("coat"), stiff: 15, loose: 9, damping: 0.50, air: 1.15, inertia: 0.29, weight: 5, limit: 0.19, clear: 0.026, open: true,
        inside: [limb("thigh_l", "calf_l", 0.080, 0.062), limb("thigh_r", "calf_r", 0.080, 0.062), limb("calf_l", "foot_l", 0.066, 0.059), limb("calf_r", "foot_r", 0.066, 0.059)] },
    { chains: chains("hair").filter((n: string): boolean => !locks.includes(n)), stiff: 17, loose: 9, damping: 0.60, air: 1.35, inertia: 0.32, weight: 18, limit: 0.26, guide: { depth: [-0.142, -0.196, -0.176, -0.148] } },
    { chains: locks, stiff: 25, loose: 15, damping: 0.68, air: 0.78, inertia: 0.15, weight: 6, limit: 0.19, lies: { on: bone("Torso") as Mesh, hold: [0.15, 0.70, 1, 1], loose: [0.014, 0.008, 0.006, 0.006], aside: [0.030, 0.022, 0.018, 0.018] } },
], bone("spine_03"));

type Pace = { action: AnimationAction; speed: number };
const mixer = new AnimationMixer(model);
function pace(name: string, speed: number): Pace {
    const clip = source.animations.find((c: AnimationClip): boolean => c.name === name);
    if (clip === undefined) { throw new Error("no clip " + name); }
    return { action: mixer.clipAction(clip), speed };
}
const paces = [pace("Idle_Loop", 0), ...GAITS.map((g: Gait): Pace => pace(g.name, g.speed))];
let now = 2;
paces[now].action.play();
function change(by: number): void {
    const before = paces[now].action;
    now = (now + by + paces.length) % paces.length;
    before.fadeOut(0.3);
    paces[now].action.reset().fadeIn(0.3).play();
}

const from = new Vector3(), speed = new Vector3();
let clock = 0, turn = 0.45, up = 0.06;
export function update(dt: number): void {
    if (input.keyboard.justPressed("ArrowRight")) { change(1); }
    if (input.keyboard.justPressed("ArrowLeft")) { change(-1); }
    if (input.pointer.isDown(0)) {
        turn -= input.pointer.movementX * 0.006;
        up = Math.max(0, Math.min(0.9, up + input.pointer.movementY * 0.004));
    } else { turn += dt * 0.25; }
}
/** Clay plays the clips between `update` and here. */
export function lateUpdate(dt: number): void {
    clock += dt;
    camera.aspect = window.innerWidth / window.innerHeight; camera.updateProjectionMatrix();
    const far = 4.3;
    camera.position.set(Math.sin(turn) * Math.cos(up) * far, 0.88 + Math.sin(up) * far, Math.cos(turn) * Math.cos(up) * far);
    camera.lookAt(0, 0.88, 0); camera.updateMatrixWorld(true);
    model.updateMatrixWorld(true);
    knees.update();
    speed.z += (paces[now].speed - speed.z) * (1 - Math.exp(-5 * dt));
    springs.update(bone("pelvis").getWorldPosition(from), speed, 0, clock, dt);
    face.update(camera, dt);
    updateToon(camera);
}
