import type { Page } from "clay/test";
import { AmbientLight, Bone, Color, DirectionalLight, Mesh, MeshStandardMaterial, LinearToneMapping, Object3D, PCFShadowMap, PerspectiveCamera, PlaneGeometry, Quaternion, Vector3 } from "three";
import { assets, process, renderer, scene } from "clay";
import { Knees } from "../reference/pilot/motion/knees";
import { paintPilot } from "../reference/pilot/drawing/look";
import { updateToon } from "../reference/pilot/drawing/toon";
import { KEY } from "../base/drawing/light";
import { ARMS_DOWN } from "../reference/pilot/pose/rig";

/**
 * Her model alone against the grey of the drawings, at their scale, so that a picture can be laid over a drawing.
 * Run it at 1000x1000; pictures are 2000x2000. Words after `--` choose what is taken: full, bust, face, close, turn, poses. Without any: full and bust.
 *   full: front, side (her left), back, right      1 px = 0.881 mm, soles at y 1985, her middle at x 1000
 *   bust: bust0, bust90 (her left side), bust180, bust45      1 px = 0.30 mm, height 1.442 m (her chin) at y 1100
 *   face: face0, 30, 45, 60, 75, 90 and -45          1 px = 0.16 mm, chin at y 1700
 *   close: hands, waist, thigh, knees, boots, shoulder, sleeve, cuff, back
 *   turn: her head every 5 degrees from the front to well behind, to see whether her face keeps its shape on the way (turn000 to turn150)
 *   poses: run, reach, crouch, twist from four sides, to look for cloth that cuts through
 */
export default async function run(page: Page): Promise<void> {
    renderer.pixelRatio = 2; renderer.samples = 4;
    renderer.toneMapping = LinearToneMapping; renderer.toneMappingExposure = 1.0;
    renderer.shadowMap.enabled = true; renderer.shadowMap.type = PCFShadowMap;
    scene.background = new Color(0xc6c9d0);
    const sun = new DirectionalLight(0xffffff, 3);
    sun.castShadow = true; sun.position.copy(KEY).multiplyScalar(10); sun.shadow.mapSize.set(2048, 2048); sun.shadow.bias = -0.0005; sun.shadow.normalBias = 0.02;
    sun.shadow.camera.left = -1.5; sun.shadow.camera.right = 1.5; sun.shadow.camera.top = 2; sun.shadow.camera.bottom = -2;
    scene.add(sun); scene.add(new AmbientLight(0xffffff, 1));
    const floor = new Mesh(new PlaneGeometry(12, 12), new MeshStandardMaterial({ color: 0xb9bcc4 }));
    floor.rotation.x = -Math.PI / 2; floor.receiveShadow = true; floor.visible = false; scene.add(floor);
    const her = assets.gltf("assets/models/pilot.glb").scene;
    scene.add(her);
    const knees = new Knees(her);
    const { face } = paintPilot(her);
    const camera = new PerspectiveCamera(5, 1, 0.05, 100);
    scene.add(camera); renderer.camera = camera;

    const bone = (name: string): Bone => { const b = her.getObjectByName(name); if (!(b instanceof Bone)) { throw new Error("no bone " + name); } return b; };
    const rest = new Map<Bone, Quaternion>();
    her.traverse((o: Object3D): void => { if (o instanceof Bone) { rest.set(o, o.quaternion.clone()); } });
    const still = (): void => { rest.forEach((q: Quaternion, b: Bone): void => { b.quaternion.copy(q); }); her.updateMatrixWorld(true); };
    /** Turn a bone about a direction in the world, in degrees. */
    const turn = (name: string, x: number, y: number, z: number, angle: number): void => {
        const b = bone(name), q = new Quaternion().setFromAxisAngle(new Vector3(x, y, z).normalize(), angle * Math.PI / 180), above = b.parent!;
        const world = q.multiply(b.getWorldQuaternion(new Quaternion()));
        b.quaternion.copy(above.getWorldQuaternion(new Quaternion()).invert().multiply(world)); b.updateMatrixWorld(true);
    };
    /** Arms as in the drawings: 76 degrees down, elbows a little bent. */
    const stand = (): void => { still(); for (const [t, s] of [["_l", -1], ["_r", 1]] as [string, number][]) { turn("upperarm" + t, 0, 0, 1, s * (76 - ARMS_DOWN)); turn("lowerarm" + t, 1, 0, 0, -8); } };

    /** `turned` degrees round her toward her left, `y` the middle of the picture, `high` metres from its bottom to its top. */
    const shoot = async (name: string, turned: number, y: number, high: number, up = 0, x = 0): Promise<void> => {
        const a = turned * Math.PI / 180, far = high / 2 / Math.tan(camera.fov * Math.PI / 360), mid = new Vector3(x * Math.cos(a), y, -x * Math.sin(a));
        camera.position.set(mid.x + Math.sin(a) * far, y + up * far, mid.z + Math.cos(a) * far); camera.lookAt(mid); camera.updateMatrixWorld();
        updateToon(camera); face.update(camera, 0); knees.update();
        await page.step(1); await page.screenshot({ path: name + ".png" });
    };
    const args = process.argv, want = (k: string): boolean => args.includes(k) || (!["full", "bust", "face", "close", "turn", "poses"].some((w: string) => args.includes(w)) && (k === "full" || k === "bust"));
    stand();
    if (want("full")) { for (const [n, t] of [["front", 0], ["side", 90], ["back", 180], ["right", -90]] as [string, number][]) { await shoot(n, t, 985 * 0.000881, 2000 * 0.000881); } }
    if (want("bust")) { for (const t of [0, 90, 180, 45]) { await shoot("bust" + String(t), t, 1.442 + 100 * 0.0003, 0.60); } }
    if (want("face")) { for (const t of [0, 30, 45, 60, 75, 90, -45]) { await shoot("face" + String(t), t, 1.442 + 700 * 0.00016, 0.32); } }
    if (want("turn")) { for (let t = 0; t <= 150; t += 5) { await shoot("turn" + String(t).padStart(3, "0"), t, 1.442 + 0.075, 0.40); } }
    if (want("close")) {
        await shoot("hands", 80, 0.83, 0.34, 0, 0.0); await shoot("handfront", 0, 0.83, 0.34, 0, 0.25); await shoot("waist", 0, 0.96, 0.44); await shoot("waistleft", 60, 0.92, 0.50); await shoot("waistback", 180, 0.96, 0.44);
        await shoot("thigh", 75, 0.80, 0.50); await shoot("knees", 0, 0.52, 0.36); await shoot("kneeside", 60, 0.52, 0.36); await shoot("boots", 0, 0.19, 0.42, 0.10); await shoot("bootside", 90, 0.19, 0.42); await shoot("bootback", 200, 0.19, 0.42);
        await shoot("shoulder", 45, 1.30, 0.44); await shoot("sleeve", 90, 1.10, 0.62); await shoot("cuff", 60, 0.94, 0.30, 0, 0.1); await shoot("backtop", 180, 1.25, 0.56, 0.15);
    }
    if (want("poses")) {
        const round = async (name: string): Promise<void> => { for (const t of [20, 110, 200, 290]) { await shoot(name + String(t), t, 0.90, 1.95, 0.06); } };
        still(); turn("thigh_l", 1, 0, 0, -55); turn("calf_l", 1, 0, 0, 80); turn("thigh_r", 1, 0, 0, 25); turn("calf_r", 1, 0, 0, 40); turn("spine_01", 1, 0, 0, 12);
        turn("upperarm_l", 1, 0, 0, 40); turn("lowerarm_l", 1, 0, 0, -60); turn("upperarm_r", 1, 0, 0, -45); turn("lowerarm_r", 1, 0, 0, -80);
        await round("run");
        still(); turn("upperarm_r", 0, 0, 1, -65); turn("upperarm_r", 0, 1, 0, 75); turn("spine_02", 0, 1, 0, 20); turn("upperarm_l", 0, 0, 1, -14); await round("reach");
        still(); turn("thigh_l", 1, 0, 0, -85); turn("calf_l", 1, 0, 0, 95); turn("thigh_r", 1, 0, 0, -30); turn("calf_r", 1, 0, 0, 90); turn("spine_01", 1, 0, 0, 20); await round("crouch");
        still(); turn("spine_01", 0, 1, 0, 25); turn("spine_03", 0, 1, 0, 25); turn("Head", 0, 1, 0, 30); turn("neck_01", 1, 0, 0, 15); await round("twist");
    }
}
