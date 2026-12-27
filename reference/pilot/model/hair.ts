import {stationaryTranslation} from '../../../base/model/stationary-translation';
import {ribbonDepthShell} from '../../../base/model/ribbon-depth-shell';
import form from "../profile/pilot-form.json";
import headCage from "../profile/pilot-neutral-quads.json";
import { taperLock, fringeLift, combLeaf, rootReliefGain, ribbonDepthOffset, rimEnvelope } from "../../../base/model/shape-forms";
import { BufferGeometry, Float32BufferAttribute, Color, Vector3 } from "three";
import { compressSurfaceClearance } from "../../../base/model/surface-transfer";
import { task } from "clay";
import { HAIR, tone } from "../drawing/toon";
import { Field, curve, slope, table } from "../../../base/model/form";
import { figureOf } from "./figure";
import { LIFT,skull } from "./head";
import { Load, quick } from "./kit";
import { Chain, HEAD, Rig } from "../pose/rig";
import { Sculpt, Stamp, clamp, mix, smoothstep } from "../../../base/model/sculpt";

/**
 * Her hair: a fringe, a long lock before each ear, and a curtain down her back that comes apart into nine points, blue on its inner side.
 *
 * Everything here is given at the size it is drawn, in metres, and only made smaller at the very end, because the head bone enlarges it again (`HEAD` in
 * rig.ts). Lines traced from the front are `[across, down]` in pixels of `1-bust-turnaround.png`, across from her middle to her left; lines traced from
 * behind are pixels of `7-back.png`. The colours are in src/player/paint/hair.ts, which also says what the numbers mean that are left for it in the uv and
 * the vertex colours.
 */

/** Where the head bone stands: her hair grows and shrinks about this point. */
const HUB = new Vector3(0, 1.446, -0.006);
function toModel(p: Vector3): Vector3 { return p.clone().sub(HUB).divideScalar(HEAD).add(HUB); }

/* ---------- the shape her hair lies on ---------- */

const MID = new Vector3(0, 1.565, 0), DEG = Math.PI / 180;
/** Rows of height and reach in millimetres, as the outline of a drawing gives them, made into reach by the angle from straight up. */
function outline(rows: number[][]): (angle: number) => number {
    return quick(rows.map(([y, r]) => { const h = y / 1000 - MID.y; return [Math.atan2(r / 1000, h) / DEG, Math.hypot(r / 1000, h)]; }), 1);
}
const TO_SIDE = outline([[1700, 0], [1699, 18], [1695, 36], [1687, 53], [1679, 64], [1667, 76], [1654, 85], [1642, 91.3], [1630, 96], [1618, 99.3], [1606, 101.7], [1594, 103.2], [1570, 104.2], [1546, 104.6], [1498, 106]]);
const TO_FRONT = outline([[1700, 0], [1697, 20], [1691, 45], [1683, 65], [1675, 80], [1667, 90.5], [1654, 101], [1642, 109], [1630, 115.3], [1618, 119.6], [1606, 122.6], [1594, 124.7], [1580, 125.3], [1570, 124.6], [1558, 122], [1546, 117], [1535, 109], [1525, 100], [1500, 88]]);
const TO_BACK = outline([[1700, 0], [1698.5, 14], [1695, 34], [1687, 55], [1679, 68], [1667, 81], [1654, 90], [1642, 97], [1630, 102.5], [1618, 106.5], [1606, 109], [1594, 110.6], [1570, 111.3], [1546, 111], [1500, 111.5]]);
/** Her hair never lies closer to her skull than this. */
const CLEAR = 0.0065;
/** The drawings are measured to the outside of their ink. */
const INK = 0.0012;
const TURNS = 48, FALLS = 26, FALL = 5;
/** How far out her skull reaches, all round. It takes a while to find, so it is looked up. */
const bone = new Float32Array((TURNS + 1) * (FALLS + 1));
function measureSkull(): void {
    const d = new Vector3();
    for (let j = 0; j <= FALLS; j++) {
        for (let i = 0; i <= TURNS; i++) {
            const a = i / TURNS * Math.PI * 2, f = j * FALL * DEG;
            d.set(Math.sin(f) * Math.sin(a), Math.cos(f), Math.sin(f) * Math.cos(a));
            let lo = 0.03, hi = 0.16;
            for (let k = 0; k < 14; k++) { const m = (lo + hi) / 2, p = toModel(d.clone().multiplyScalar(m).add(MID)); if (skull(p.x, p.y, p.z) < 0) { lo = m; } else { hi = m; } }
            // Her ears stand out of her hair. The rest of her skull lies well inside the drawn outline.
            bone[j * (TURNS + 1) + i] = Math.abs(d.x) > 0.85 && Math.abs(d.y) < 0.55 ? Math.min(lo, TO_SIDE(j * FALL) - 0.018) : lo;
        }
    }
}
function skullReach(d: Vector3): number {
    const a = Math.atan2(d.x, d.z) / (Math.PI * 2), x = (a < 0 ? a + 1 : a) * TURNS, y = clamp(Math.acos(clamp(d.y, -1, 1)) / DEG / FALL, 0, FALLS - 0.001), i = Math.min(TURNS - 1, Math.floor(x)), j = Math.floor(y), w = TURNS + 1;
    return mix(mix(bone[j * w + i], bone[j * w + i + 1], x - i), mix(bone[(j + 1) * w + i], bone[(j + 1) * w + i + 1], x - i), y - j);
}
/** The larger of two, without a crease between them. */
function larger(a: number, b: number): number { const k = 0.005, h = Math.max(0, k - Math.abs(a - b)) / k; return Math.max(a, b) + h * h * k * 0.25; }
/** Eases the ridge that a cut sharper than an ellipse would have where it crosses the axis. */
function eased(v: number, k: number): number { return (Math.sqrt(v * v + k * k) - k) / (Math.sqrt(1 + k * k) - k); }
/** How far from MID her hair lies in a direction. */
function reach(d: Vector3): number {
    const f = Math.acos(clamp(d.y, -1, 1)) / DEG, h = Math.max(1e-6, Math.hypot(d.x, d.z)), s = Math.abs(d.x) / h, c = Math.abs(d.z) / h;
    // From above her fringe is more pointed than round. That leaves room for her face between the locks.
    const e = d.z > 0 ? mix(mix(2, 2.1, smoothstep(5, 28, f)), 1.5, smoothstep(28, 72, f)) : mix(2, 2.2, smoothstep(5, 35, f)), soft = d.z > 0 ? smoothstep(28, 72, f) : 0;
    const drawn = Math.pow(Math.pow(mix(s, eased(s, 0.14), soft) / TO_SIDE(f), e) + Math.pow(mix(c, eased(c, 0.10), soft) / (d.z > 0 ? TO_FRONT(f) : TO_BACK(f)), e), -1 / e);
    return larger(drawn - INK, skullReach(d) + CLEAR);
}
/** How far above that a point lies. */
function above(p: Vector3): number { const d = p.clone().sub(MID), r = d.length(); return r - reach(d.multiplyScalar(1 / r)); }
function onHead(d: Vector3, lift: number): Vector3 { const n = d.clone().normalize(); return n.multiplyScalar(reach(n) + lift).add(MID); }

/** Metres per pixel of the two drawings, and the height of her chin in the first and of her soles in the second. */
const BUST = 0.000801, FULL = 0.000881;
function high(py: number): number { return 1.442 + (580 - py) * BUST; }
/** A place traced from the front, laid on her head. With a third number it lies that many millimetres in front of her middle instead. */
function spot(q: number[], lift: number): Vector3 {
    const p = new Vector3(q[0] * BUST, high(q[1]), 0);
    if (q.length > 2) { p.z = q[2] / 1000; return p; }
    let lo = 0, hi = 0.17;
    for (let i = 0; i < 18; i++) { p.z = (lo + hi) / 2; if (above(p) < lift) { lo = p.z; } else { hi = p.z; } }
    return p;
}

// Pilot-specific rest-space crown binding. The head, face, optical mesh and
// long fringe tips stay unchanged; this seats the air above the fixed skull.
const crown=form.hair.crownSeat;
const crownSupport=new BufferGeometry().setAttribute('position',new Float32BufferAttribute(headCage.vertices.flat(),3));
crownSupport.setIndex(headCage.faces.flatMap(f=>{const t:number[]=[];for(let j=1;j<f.length-1;j++)t.push(f[0],f[j],f[j+1]);return t;}));
const crownCompressor=compressSurfaceClearance(crownSupport,{
    maximum:crown.maxDropMm*.001,remaining:crown.remainingMm*.001,gain:crown.thicknessGain,derivativeStep:.00007,
    weight:p=>smoothstep(crown.startHeight,crown.fullHeight,p.y)
},i=>headCage.vertices[i][1]>crown.startHeight-.065);

/* ---------- the curtain ---------- */

/**
 * Its shape at each height, in millimetres: height, half width, how far back it hangs in the middle and at its front edge, and the angle from the middle of
 * her back round to that edge.
 */
const DRAPE = [
    [1020, 144, -184, -136, 82], [1050, 147, -196, -142, 83], [1078, 150, -204, -149, 84], [1110, 152, -208, -155, 85], [1150, 153, -206.5, -156, 86], [1184, 151, -200, -152, 88],
    [1210, 147, -192, -147, 89], [1237, 142, -183, -140, 90], [1263, 134.5, -173, -132, 91], [1290, 125.5, -161, -124, 92], [1322, 117, -148, -112, 95], [1354, 111, -137, -97, 101],
    [1386, 105.5, -128.5, -74, 100], [1400, 104.5, -126, -60, 101], [1426, 103.7, -120, -42, 107], [1442, 103.6, -117.5, -34, 113], [1456, 103.9, -115, -30, 118], [1470, 104.4, -113.5, -27, 121],
    [1490, 104.8, -111.7, -22, 123], [1504, 104.8, -111.2, -20, 124], [1520, 104.7, -111, -23, 125], [1538, 104.5, -111, -26, 123], [1548, 104.3, -111, -20, 119], [1556, 104.1, -111.2, 4, 113],
    [1563, 104, -111.3, 24, 115], [1572, 103.8, -111.3, 36, 119], [1583, 103.4, -111.1, 42, 122], [1600, 102.3, -110, 48, 126],
];
/**
 * The drawing spreads her hair over her shoulder blades. In the picture of the bridge, where she is seen from behind all the time, it falls sleek and hardly wider
 * than her head, and runs out in a fine point: this is the share of the drawn width that is left at each height.
 */
const SLEEK = quick(form.hair.back.spread,1);
/** How much lower than drawn a place in its last stretch hangs, in metres: in the middle the longest point reaches her belt, toward the edges it is cut shorter. */
function longer(q: number, y: number): number { return (.001*mix(form.hair.back.lengthBiasMm[0],form.hair.back.lengthBiasMm[1], smoothstep(0.05, 0.80, Math.abs(q)))) * smoothstep(1.320, 1.060, y); }
/** Above this height it lies on her head. */
const EAVES = 1.600;
const HALF = quick(DRAPE, 1), BACK = quick(DRAPE, 2), EDGE = quick(DRAPE, 3), ROUND = quick(DRAPE, 4);
/** Height, and where from front to back her hair is widest there. By her ears that has to change slowly, or the curtain would swell out behind them. */
const WIDEST = quick([[1420, -60], [1450, -50], [1490, -41], [1520, -35], [1548, -29], [1563, -24], [1580, -17], [1600, -10.5]], 1);
/** Its cross section: `u` from 0, the middle of her back, to 1, its edge; `h` in millimetres. An arc back from where it is widest, and another round to the edge. */
// The posterior hair aperture follows the *actual edited* helix. This
// boundary is independent of projected ear colour or a particular turn.
const windowProfile=form.hair.earPocket.posteriorDrape;
// The lateral edge of the curtain returns toward the neck below the lobe.
// This does not move the anterior lock, the exposed helix, or either hair rig.
const neckForm = windowProfile.lowerNeckReturn;
const posteriorNeckReturn = stationaryTranslation({
    axis: 2, distance: .001 * neckForm.advanceMm, derivativeStep: .00005,
    weight: (_x, y, z) => {
        const [low, body, crest, top] = neckForm.heightBandMm, [rear, rim] = neckForm.depthRampMm;
        return smoothstep(low, body, 1000*y) * (1-smoothstep(crest, top, 1000*y)) * smoothstep(rear, rim, 1000*z);
    },
});
// A common rest-space projected rim for BOTH clothing edges, taken from
// one editable auricle loop. Using disjoint roof/rear contours makes an
// artifical spike where the curtain overtakes the scalp shell in profile.
const rim0=headCage.loops['Auricle.L'][windowProfile.helixRing].map(i=>headCage.vertices[i]);
const mid=(axis:number)=>(Math.min(...rim0.map(p=>p[axis]))+Math.max(...rim0.map(p=>p[axis])))/2;
const my=mid(1), mz=mid(2);
const helix=rim0.map(p=>[p[0],my+(p[1]-my)*windowProfile.rimScale[0]+windowProfile.rimShiftMm[0]*.001,
    mz+(p[2]-mz)*windowProfile.rimScale[1]+windowProfile.rimShiftMm[1]*.001]);
const ymin=Math.min(...helix.map(p=>p[1])),ymax=Math.max(...helix.map(p=>p[1]));
const roofMinZ=Math.min(...helix.map(p=>p[2])),roofMaxZ=Math.max(...helix.map(p=>p[2]));
const aperture=rimEnvelope(helix.map(p=>[p[1],p[2]]),1.e-7);
const posteriorHelix=(y:number)=>aperture(0,y)[0];
const helixRoof=(z:number)=>aperture(1,z)[1];
const roofWeight=(z:number)=>smoothstep(roofMinZ-windowProfile.roofSpreadMm[0]*.001,roofMinZ+.002,z)*(1-smoothstep(roofMaxZ-.002,roofMaxZ+windowProfile.roofSpreadMm[1]*.001,z));
const joinY=ymax+windowProfile.joinAboveRimMm*.001;
const joinForward=windowProfile.frontAtJoinMm*.001;
const windowBand=(y:number)=>smoothstep(ymin-windowProfile.fadeMm*.001,ymin+.002,y)*(1-smoothstep(joinY,joinY+windowProfile.upperBlendMm*.001,y));
function drapeFront(y:number){
 const old=posteriorHelix(y);
 return y<=ymax?old:mix(old,joinForward,smoothstep(ymax,joinY,y));
}
function round(u: number, h: number): Vector3 {
    const e = EDGE(h) - 17*Math.exp(-((h-1557)**2)/270) - 6*Math.exp(-((h-1542)**2)/440), b = BACK(h), all = ROUND(h) * DEG, a = Math.abs(u) * all, c = Math.cos(all), near = smoothstep(1420, 1500, h);
    const wide = mix(e + (b - e) * c / (c - 1), Math.min(WIDEST(h), e - 3), near), k = 1 + 0.12 * near * smoothstep(1600, 1560, h), across = HALF(h) * SLEEK(h) * Math.sign(u);
    if (a >= Math.PI / 2) { return new Vector3(across * Math.sin(a), h, wide + (e - wide) * Math.cos(a) / c); }
    return new Vector3(across * Math.pow(Math.sin(a), k), h, wide - (wide - b) * Math.pow(Math.cos(a), k));
}
/**
 * By her ears the curtain is narrower than over them. Were it squeezed evenly there, all its strands would swerve; so they fall straight and only those next
 * to the edge draw together. This says, for heights from LOWER up in steps of 5 mm, how far round each fortieth of the curtain lies, from 0 to 1.
 */
const LOWER = 1380, STAGES = 44, PLACES = 40, lie = new Float32Array((STAGES + 1) * (PLACES + 1));
function lay(): void {
    const lengths = (h: number): number[] => {
        const out = [0];
        for (let i = 1; i <= PLACES; i++) { out.push(out[i - 1] + round(i / PLACES, h).distanceTo(round((i - 1) / PLACES, h))); }
        return out;
    };
    const over = lengths(EAVES * 1000), whole = over[PLACES];
    for (let j = 0; j <= STAGES; j++) {
        const here = lengths(LOWER + j * 5), most = Math.min(1, here[PLACES] / whole), rows = here.map((l, i) => [l, i / PLACES]);
        for (let i = 0; i <= PLACES; i++) { const t = over[i] / whole; lie[j * (PLACES + 1) + i] = table(rows, whole * t / Math.pow(1 + Math.pow(t, 9) * (Math.pow(most, -9) - 1), 1 / 9)); }
    }
}
/** A place in the curtain: `q` from -1, its edge on her right, to 1 on her left. */
function drape(q: number, y: number): Vector3 {
    const h = y * 1000, k = Math.min(1, Math.abs(q)) * PLACES, i = Math.min(PLACES - 1, Math.floor(k)), g = clamp((h - LOWER) / 5, 0, STAGES - 0.001), j = Math.floor(g), w = PLACES + 1;
    const straight = mix(mix(lie[j * w + i], lie[j * w + i + 1], k - i), mix(lie[(j + 1) * w + i], lie[(j + 1) * w + i + 1], k - i), g - j);
    const p = round(Math.sign(q) * mix(straight, Math.abs(q), smoothstep(1.540, 1.380, y)), h).multiplyScalar(0.001);
    // Should her skull be bigger than the drawing leaves room for, the hair goes round it.
    const d = p.clone().sub(MID), r = d.length();
    d.multiplyScalar(1 / r).multiplyScalar(larger(r, skullReach(d) + CLEAR)).add(MID);
    const anchor=toModel(d),band=windowBand(anchor.y)*smoothstep(.77,1,Math.abs(q));
    if(band>0){const want=drapeFront(anchor.y);
        d.z+=HEAD*band*Math.min(mix(windowProfile.maxAdvanceMm,windowProfile.upperAdvanceMm,smoothstep(ymax-.004,joinY,anchor.y))*.001,Math.max(0,want-anchor.z));}
    d.y -= longer(q, y);
    return d;
}
/** Where round the curtain, from -1 to 1, a place `x` metres beside her middle lies. */
function placeAt(x: number, y: number): number { const h = y * 1000; return Math.asin(clamp(x * 1000 / (HALF(h) * SLEEK(h)), -1, 1)) / (ROUND(h) * DEG); }
/** The same, `s` down its length: 0 at the parting, 1 at the eaves, from there on 1 more for every metre. */
function fall(q: number, s: number): Vector3 {
    if (s >= 1) { return drape(q, EAVES - (s - 1)); }
    const z = mix(-0.018, 0.052, Math.pow(Math.min(1, Math.abs(q)), 1.2)), a = onHead(new Vector3(0, 0.1345, z), 0), b = drape(q, EAVES);
    const from = new Vector3(b.x * 0.5, a.y, mix(a.z, b.z, 0.5) + 0.006 * q * q), to = b.clone().add(new Vector3(0, 0.050, 0.010 * q * q)), r = 1 - s;
    const p = a.multiplyScalar(r * r * r).addScaledVector(from, 3 * r * r * s).addScaledVector(to, 3 * r * s * s).addScaledVector(b, s * s * s);
    return onHead(p.sub(MID), above(b) * smoothstep(0, 1, s));
}

/* ---------- strands ---------- */

/** What a strand is, for the paint. */
const CURTAIN = 0, FRINGE = 1, SIDE = 2, CAP = 3, UNDER = 4;

type Strand = {
    kind: number;
    guideId?:number;
    /** The long lock in front of the ear, including its own split ends; not the shoulder drape. */
    frontLock?:boolean;
    /** The thin rear shoulder wisp belongs to the posterior curtain edge, never the frontal lock. */
    rearWisp?:boolean;
    /** A place on the surface it follows: `c` across from -1 to 1, a little beyond either way too, and `t` along. */
    face: (c: number, t: number) => Vector3;
    /** Where its points lie across and along. */
    across: number[]; along: number[];
    /** Where along it each edge parts from its neighbour, where the edge is quite free, and where it ends. */
    part: number[][];
    lift?: (c: number, t: number) => number;
    /** Metres its free edges bend inward, and how thick it is. */
    bend: number | ((t: number) => number); thick: number;
    /** Place round her head, for the drawing that goes over several strands. */
    around: (c: number, t: number) => number;
    hang: (c: number, t: number, p: Vector3, load: Load) => void;
    /** How each place gives way when she is seen from the side, in metres: back, and out toward the viewer, so that it still lies over what is under it. */
    aside?: (p: Vector3, c: number) => number[];
    /** Where along its two edges a line begins, if that is not where they part. */
    line?: number;
};
const WIDE = [-1, -0.90, -0.66, -0.34, 0, 0.34, 0.66, 0.90, 1], SLIM = [-1, -0.80, 0, 0.80, 1];

/** Fixed drawing-space deformation of the seven finished fringe leaves together.
 * The underside and neighbouring leaf share exactly the same field. In particular
 * neither normal recomputation at the near-singular tip nor shifting the camera
 * can change which side of a lock a vertex lies on. Coordinates here refer to
 * the author's source drawing (pixels), not a viewer/camera screen.
 */
const forkWeb=form.hair.foreheadWeb;
// The same smooth interpolation is used for the peak and the displacement.
for(let i=0;i<forkWeb.stationsPx.length;i++){
    const [x,peak,d]=forkWeb.stationsPx[i],[root,tip]=forkWeb.anchorYpx;
    if(![x,peak,d,root,tip].every(Number.isFinite)||!(root<peak&&peak<tip)||
      (i>0&&x<=forkWeb.stationsPx[i-1][0])||
      (d>=0?1.5*d>=tip-peak:-1.5*d>=peak-root))
        throw Error('Forehead web must stay strictly ordered in physical drawing space');
}
function webDrop(x:number,y:number):number {
    const px=x/BUST,py=580-(y-1.442)/BUST, rows=forkWeb.stationsPx;
    if(px<=rows[0][0]||px>=rows[rows.length-1][0])return 0;
    let j=0;while(j<rows.length-2 && px>rows[j+1][0])j++;
    const [x0,y0,d0]=rows[j],[x1,y1,d1]=rows[j+1];
    const k=smoothstep(x0,x1,px),yc=mix(y0,y1,k),delta=mix(d0,d1,k);
    const [root,tip]=forkWeb.anchorYpx;
    return -BUST*delta*smoothstep(root,yc,py)*(1-smoothstep(yc,tip,py));
}
// The artist's unequal brush tips frame the eyes, unlike the height of the
// undressed centre-line handles from the auxiliary video. Retarget the finished
// rest shape (including each underside and rim), not UVs or a view-time pose.
const brushRest=new Map(form.hair.forelockBrushRest.map(b=>{
    const [high,low]=b.axialTopBottomMm,[left,right]=b.lateralStartEndMm;
    if(!(low<high&&left<right&&b.rootSideFraction>=0&&b.rootSideFraction<=1&&b.dropMm>=0))
        throw Error('Invalid authored brush section');
    return [b.leafId,stationaryTranslation({axis:1,distance:-.001*b.dropMm,derivativeStep:.00005,
        weight:(x,y)=>smoothstep(high,low,y*1000)*mix(b.rootSideFraction,1,smoothstep(left,right,1000*x))})] as const;
}));
const fringeShell=ribbonDepthShell(new Vector3(0,0,1));

/** Gives a strand its body and hangs it on the bones. */
function build(rig: Rig, to: Sculpt, o: Strand): void {
    const n = o.along.length, m = o.across.length, s: Stamp = { position: [], normal: [], uv: [], index: [] }, joints: number[] = [], weights: number[] = [], data: number[] = [], load = new Load();
    const top: Vector3[] = [], low: Vector3[] = [], out: Vector3[] = [], side: Vector3[] = [], half: number[] = [], loose: number[] = [], own: number[] = [];
    const free = (c: number, t: number): number => { const [a, b] = o.part[c < 0 ? 0 : 1]; return smoothstep(a, b, t); };
    const last = o.along[n - 1], axis = new Vector3();
    // Which way is out, for the strand as a whole: an edge that curls in may well face the middle of her head.
    let outward = 0;
    for (let j = 1; j + 1 < n; j++) {
        const p = o.face(0, o.along[j]);
        outward += o.face(0.1, o.along[j]).sub(o.face(-0.1, o.along[j])).cross(o.face(0, o.along[j + 1]).sub(p)).dot(p.sub(axis.set(0, p.y - 0.02, 0.01)));
    }
    for (let j = 0; j < n; j++) {
        // A closed cap has coincident seam ends; their distance is not its
        // diameter. Treating it as a taper copied its degenerate pole normal
        // down every ring. Bilateral locks still use their edge-to-edge width.
        const t = o.along[j], w = o.face(o.kind===CAP?0:-1,t).distanceTo(o.face(1,t)) / 2, a = Math.max(o.along[0], t - 0.004), b = Math.min(last, t + 0.004), bend = typeof o.bend === "number" ? o.bend : o.bend(t);
        half.push(w);
        for (let i = 0; i < m; i++) {
            const c = o.across[i], p = o.face(c, t), du = o.face(c + 0.03, t).sub(o.face(c - 0.03, t)), dv = o.face(c, b).sub(o.face(c, a)), f = new Vector3().crossVectors(du, dv);
            // At its very point it has no width left to tell which way it faces.
            if (w < 0.0004 && j > 0) { f.copy(out[(j - 1) * m + i]); du.copy(side[(j - 1) * m + i]); } else { if(f.lengthSq()<1e-16&&o.kind===CAP) f.copy(p).sub(MID).normalize().multiplyScalar(outward<0?-1:1); f.normalize(); if (outward < 0) { f.negate(); } du.normalize(); }
            const e = free(c, t), deep = Math.min(bend, w * 0.5) * e * Math.pow(Math.abs(c), 2.6), body = Math.min(o.thick, w * 0.7) * mix(1, Math.sqrt(Math.max(0, 1 - c * c)), e), up = o.lift === undefined ? 0 : o.lift(c, t);
            if(o.kind===FRINGE){
                const [outer,inner]=fringeShell(p,up-deep,body);top.push(outer);low.push(inner);
            }else{
                top.push(p.clone().addScaledVector(f, up-deep));low.push(p.clone().addScaledVector(f, up-deep-body));
            }
            out.push(f); side.push(du); loose.push(e);
            const [open, , end] = o.part[c < 0 ? 0 : 1], [over, , stop] = o.part[c < 0 ? 1 : 0], from = o.line === undefined ? open : o.line, other = o.line === undefined ? over : o.line, near = (t - from) / (end - from);
            own.push(mix(near, (t - other) / (stop - other), 0.5 * (1 - Math.abs(c))));
        }
    }
    const nor = new Vector3(), du = new Vector3(), dv = new Vector3(), k = (j: number, i: number): number => j * m + i;
    for (let back = 0; back < 2; back++) {
        const g = back === 0 ? top : low;
        for (let j = 0; j < n; j++) {
            for (let i = 0; i < m; i++) {
                const q = k(j, i), p = g[q], c = o.across[i], t = o.along[j];
                nor.copy(out[q]);
                if (half[j] > 0.0004) {
                    du.copy(g[k(j, Math.min(m - 1, i + 1))]).sub(g[k(j, Math.max(0, i - 1))]);
                    dv.copy(g[k(Math.min(n - 1, j + 1), i)]).sub(g[k(Math.max(0, j - 1), i)]);
                    du.cross(dv).normalize(); if(du.lengthSq()<1e-14 && o.kind===CAP) du.copy(nor);
                    if (du.dot(nor) < 0) { du.negate(); }
                    // A flush edge shares the light of its neighbour.
                    if (Math.abs(c) === 1) { du.lerp(nor, 1 - loose[q]); }
                    nor.copy(du);
                }
                if (back === 1) { nor.negate(); }
                // The outline needs a free edge to look sideways.
                if (Math.abs(c) === 1) { nor.lerp(side[q].clone().multiplyScalar(c), 0.72 * loose[q]); }
                nor.normalize();
                const r = toModel(p);
                if(o.kind===FRINGE){
                    const eps=.00004,dx=(webDrop(p.x+eps,p.y)-webDrop(p.x-eps,p.y))/(2*eps),dy=(webDrop(p.x,p.y+eps)-webDrop(p.x,p.y-eps))/(2*eps);
                    r.y+=webDrop(p.x,p.y)/HEAD;
                    const yy=nor.y/(1+dy);nor.set(nor.x-dx*yy,yy,nor.z).normalize();
                    const sculpt=brushRest.get(o.guideId??0);
                    if(sculpt){const [P,N]=sculpt.frame(r.x,r.y,r.z,nor.x,nor.y,nor.z);r.set(...P);nor.set(...N);}

                }
                if(o.kind===SIDE){
                    // The anterior curtain sweeps in front of the concha;
                    // only its rear edge follows the repositioned real pinna.
                    // Preserve the front edge by smoothly narrowing the ribbon.
                    const st=form.hair.earPocket,e=form.ear,dy=(r.y-LIFT-e.center[1])/(st.forelockHeightMm*.001),dz=(r.z-e.center[2])/(st.forelockDepthMm*.001);
                    const beforeEye=smoothstep(st.eyeSideDepth[0],st.eyeSideDepth[1],r.z),ey=(r.y-LIFT-st.eyeHeightY)/st.eyeHeightRadius;
                    r.z+=st.forelockMm*.001*Math.exp(-1.35*dy*dy-1.15*dz*dz)-st.eyeEdgeReturnMm*.001*beforeEye*Math.exp(-ey*ey);
                    // Drawn from both true profiles. The back edge wraps just
                    // in front of the tragus while the dependent lower ribbon
                    // falls forward by the cheek. Both limits are part of this
                    // physical strand, not a separate patch stuck on the ear.
                    r.z+=ribbonDepthOffset(o.frontLock ? st.frontLockRimDepthMm : st.lockRimDepthMm,(r.y-LIFT-e.center[1])*1000,c);
                    if(o.frontLock) {
                        // Rotate the upper margin around the actual temple; the
                        // lower free border turns inward only where the final
                        // skin section has room. Negative X offsets at the crest
                        // would instead drive the strip beneath the cheek.
                        const Y=(r.y-LIFT-e.center[1])*1000, rows=st.frontLockWrapXMm, sign=Math.sign(r.x);
                        // Only the posterior margin turns back toward the helix. The
                        // front lip keeps its measured clearance over the cheek.
                        const off=(h:number,w:number)=>ribbonDepthOffset(rows,h,w)+.001*table(st.frontLockEarReturnMm,h,1)*smoothstep(-.48,.92,w);
                        const dx=off(Y,c),dy=(off(Y+.1,c)-off(Y-.1,c))*5000;
                        const dc=(off(Y,c+.002)-off(Y,c-.002))*250;
                        const grad=side[q].clone().multiplyScalar(HEAD*dc/Math.max(half[j],.001));grad.y+=dy;grad.multiplyScalar(sign);
                        const det=1+grad.x;
                        if(det<.35)throw Error('Front lock wraps over its own cross-section');
                        nor.addScaledVector(grad,-nor.x/det).normalize();
                        r.x+=sign*dx;
                    }
                }
                if(o.kind===CAP || o.kind===CURTAIN){
                    // The roots grow behind the pinna. Recess this *mesh*, rather
                    // than cut the visible ear with a straight hair edge / alpha.
                    const st=form.hair.earPocket, e=form.ear,dy=r.y-LIFT-e.center[1],dz=r.z-e.center[2],rad=Math.hypot((dz+st.rake*dy)/(st.spanMm[0]*.001),dy/(st.spanMm[1]*.001));
                    const gate=(.64-st.posteriorCoverage*(1-smoothstep(-.016,.005,dz))*smoothstep(-.012,.01,dy))*(1-smoothstep(.78,1.50,rad))*smoothstep(.032,.065,Math.abs(r.x));
                    const surface=e.center[0]-e.flare*dz+e.tilt*dy-(st.sideClearanceMm*.001);
                    let recess=gate;
                    if(o.kind===CURTAIN){const rear=posteriorHelix(r.y),outside=1-smoothstep(rear-.009,rear+.002,r.z);
                        recess*=1-windowBand(r.y)*outside*windowProfile.rearRelease;}
                    if(o.kind===CAP){const roof=helixRoof(r.z),support=roofWeight(r.z)*smoothstep(roof-.0008,roof+.0034,r.y)*smoothstep(.042,.064,Math.abs(r.x));
                      recess*=1-support;r.x+=Math.sign(r.x)*windowProfile.roofSeatMm*.001*support*(1-smoothstep(roof+.008,roof+.025,r.y));}
                    r.x-=Math.sign(r.x)*Math.max(0,Math.abs(r.x)-surface)*recess;
                }
                if(o.kind===CURTAIN || o.rearWisp){
                    const [pt,n]=posteriorNeckReturn.frame(r.x,r.y,r.z,nor.x,nor.y,nor.z);
                    r.set(...pt); nor.set(...n);
                }
                crownCompressor.frame(r,nor);
                s.position.push(r.x, r.y, r.z); s.normal.push(nor.x, nor.y, nor.z);
                s.uv.push(100*(o.guideId??0)+10 * (o.kind + 5 * back) + 5 + o.around(c, t), p.y);
                const way = o.aside === undefined ? [0, 0] : o.aside(p, c);
                data.push(c, half[j], own[q], Math.round(clamp(way[0] / HEAD * 8000, 0, 511)) + 512 * Math.round(clamp(way[1] / HEAD * 1000, 0, 31)));
                load.clear(); o.hang(c, t, p, load); load.write(joints, weights);
            }
        }
    }
    // Which way round the front lies.
    du.copy(top[k(1, 1)]).sub(top[k(1, 0)]); dv.copy(top[k(2, 0)]).sub(top[k(1, 0)]);
    const right = du.cross(dv).dot(out[k(1, 0)]) > 0, all = n * m;
    const quad = (a: number, b: number, c: number, d: number, turn: boolean): void => { if (turn) { s.index.push(a, b, d, a, d, c); } else { s.index.push(a, d, b, a, c, d); } };
    for (let j = 0; j + 1 < n; j++) {
        for (let i = 0; i + 1 < m; i++) { const a = k(j, i), b = k(j, i + 1), c = k(j + 1, i), d = k(j + 1, i + 1); quad(a, b, c, d, right); quad(all + a, all + b, all + c, all + d, !right); }
        // The two sides already meet where an edge is free. Flush edges stay open: a wall there would show as specks of outline.
    }
    if (o.kind === SIDE) {
        // Only the locks before her ears stand higher than what they lie on, and get one, painted like the cap.
        for (const i of [0, m - 1]) {
            const first = s.position.length / 3;
            for (let j = 0; j < n; j++) {
                for (const v of [k(j, i), all + k(j, i)]) {
                    for (let c = 0; c < 3; c++) { s.position.push(s.position[v * 3 + c]); s.normal.push(s.normal[v * 3 + c]); }
                    s.uv.push(10 * CAP + 5, s.uv[v * 2 + 1]);
                    for (let c = 0; c < 4; c++) { data.push(data[v * 4 + c]); joints.push(joints[v * 4 + c]); weights.push(weights[v * 4 + c]); }
                }
            }
            for (let j = 0; j + 1 < n; j++) {
                const a = first + j * 2;
                if (loose[k(j, i)] < 1) { if (i === 0) { quad(a + 1, a, a + 3, a + 2, right); } else { quad(a, a + 1, a + 2, a + 3, right); } }
            }
        }
    }
    let at = 0;
    to.skinned(s, joints, weights, new Color(0, 0, 0), (p) => {
        // Kept small, because the outline takes its tint from the paint.
        p.r = data[at] * 0.02; p.g = data[at + 1] * 0.5; p.b = data[at + 2] * 0.02;
        p.a = tone(HAIR, 0.92) + 2 * data[at + 3] + (p.x > 0 ? 1 : 0);
        at += 4;
    });
}

/** Steps along a strand: evenly from `a` to `b`, closer together at the end when `ease` is above 1. */
function steps(a: number, b: number, count: number, ease = 1): number[] {
    const out: number[] = [];
    for (let i = 0; i <= count; i++) { out.push(mix(a, b, 1 - Math.pow(1 - i / count, ease))); }
    return out;
}

/* ---------- bones ---------- */

/** Chains down the curtain, by their place in it, and the heights of their joints. */
const RIBS = [-0.92, -0.60, -0.30, 0, 0.30, 0.60, 0.92], JOINTS = [1.500, 1.390, 1.270, 1.150, 1.040];
/** The same for the locks before her ears, with how far beside and before her middle a lock's own middle lies there: its bones run through it, as it lies on her chest. */
const LOCK_LINE = [[1.500, 0.0790, 0.0370], [1.436, 0.0756, 0.0265], [1.372, 0.0800, 0.0440], [1.306, 0.0993, 0.0860], [1.226, 0.1025, 0.1075]], LOCK_JOINTS = LOCK_LINE.map((q) => q[0]);

/* ---------- tracings ---------- */

/** Lines from the split to the point, in `7-back.png`: first where the edge still lies along its neighbour, `shared` of them, then its own way. */
type Cut = { shared: number[][]; left: number[][]; right: number[][] };
/** What parts one point of the curtain from the next, from her left to her right: `left` belongs to the point on the left of the drawing. */
const CUTS: Cut[] = [
    { shared: [[250, 520], [240, 560], [232, 598]], left: [[222, 630], [215, 660], [213, 690], [214, 720], [219, 742], [232, 766]], right: [[231, 640], [232, 680], [238, 720], [254, 755], [278, 779]] },
    { shared: [[270, 540], [263, 580], [258, 630]], left: [[255, 660], [254, 690], [256, 720], [262, 745], [278, 779]], right: [[259, 660], [264, 690], [276, 720], [296, 750], [331, 787]] },
    { shared: [[318, 440], [317, 480], [311, 540], [307, 600], [308, 660]], left: [[310, 700], [316, 740], [331, 787]], right: [[311, 680], [318, 712], [332, 750], [358, 788]] },
    { shared: [[333, 520], [331, 560], [330, 620], [332, 680]], left: [[337, 712], [344, 745], [358, 788]], right: [[338, 712], [352, 750], [381, 795]] },
    { shared: [[427, 440], [430, 490], [433, 560], [432, 620], [425, 680]], left: [[417, 710], [402, 755], [381, 795]], right: [[419, 710], [414, 750], [400, 790]] },
    { shared: [[446, 600], [446, 640], [443, 700]], left: [[439, 730], [424, 762], [400, 790]], right: [[442, 725], [437, 755], [426, 787]] },
    { shared: [[463, 430], [467, 460], [480, 540], [486, 610]], left: [[486, 640], [482, 680], [470, 720], [450, 760], [426, 787]], right: [[490, 640], [492, 680], [491, 720], [485, 750], [466, 789]] },
    { shared: [[503, 535], [514, 575], [519, 605]], left: [[521, 640], [521, 675], [514, 720], [497, 760], [466, 789]], right: [[528, 640], [535, 680], [537, 715], [533, 745], [518, 770]] },
];
/** Heights where each of them begins to open and is quite open. */
const OPEN = [[1.300, 1.215], [1.285, 1.205], [1.350, 1.240], [1.265, 1.170], [1.350, 1.235], [1.205, 1.130], [1.365, 1.245], [1.290, 1.210]];

/** Where the parts of her fringe meet, from the parting down: first together, then `left` and `right` of the gap. The first and last lie under her locks. */
const FRINGES: Cut[] = [
    { shared: [[-4, 262], [-36, 276], [-56, 286], [-74, 300], [-88, 324], [-98, 354], [-103, 390], [-102, 420]], left: [], right: [[-100, 432], [-98, 438], [-95, 444], [-92, 449], [-87, 452]] },
    { shared: [[-3, 262], [-8, 274], [-17, 290], [-26, 308], [-34, 326], [-39, 345], [-42, 358], [-43, 367]], left: [[-50, 383], [-60, 405], [-72, 428], [-82, 443], [-87, 452]], right: [[-43, 385], [-41, 405], [-35, 428], [-25, 447], [-14, 459]] },
    { shared: [[-2, 262], [-5, 274], [-11, 292], [-17, 315], [-22, 338], [-26, 362], [-27.5, 385], [-26, 405]], left: [[-24.5, 418], [-22.5, 430], [-20, 441], [-17.5, 450], [-14, 459]], right: [[-23.5, 420], [-19, 433], [-13, 445], [-6.5, 454], [0, 461]] },
    { shared: [[-1, 262], [-2.5, 274], [-6, 292], [-10, 315], [-14, 340], [-17, 365], [-18, 388], [-16, 408]], left: [[-13, 420], [-9.5, 431], [-6.5, 441], [-3.5, 451], [0, 461]], right: [[-12, 422], [-7, 435], [-1, 446], [7, 454], [17, 459.5]] },
    { shared: [[1, 262], [2, 274], [3.5, 292], [5, 315], [6, 340], [6.5, 365], [8, 388], [10, 408]], left: [[11.5, 420], [13, 431], [14.5, 441], [15.5, 450], [17, 459.5]], right: [[12, 421], [15, 433], [19, 443], [23, 450], [28, 456]] },
    { shared: [[2, 262], [5, 274], [11, 290], [18, 308], [24.5, 328], [27.5, 350], [29, 370], [29.5, 386]], left: [[29.5, 402], [29.5, 418], [29.5, 432], [29, 445], [28, 456]], right: [[33, 402], [39, 418], [48, 432], [57, 441], [65, 445]] },
    { shared: [[3, 262], [8, 274], [17, 290], [28, 308], [38, 328], [45, 350], [50, 372], [56.5, 395]], left: [[60, 408], [62.5, 420], [64, 430], [65, 438], [65, 445]], right: [[63, 409], [69, 421], [76, 433], [82, 443], [88, 453]] },
    { shared: [[4, 262], [36, 276], [56, 286], [74, 300], [88, 324], [98, 354], [103, 390], [102, 420]], left: [[100, 432], [98, 438], [95, 444], [92, 449], [88, 453]], right: [] },
];
/** Where along them a line between the two begins to show, and where they are quite apart, from 0 to 1. */
const COMB = [[0.75, 0.95], [0.34, 0.58], [0.42, 0.68], [0.46, 0.70], [0.38, 0.68], [0.30, 0.56], [0.40, 0.60], [0.75, 0.95]];

/** The lock before her left ear: the edge toward her face, and the one toward her ear. */
const LOCK_IN = [
    [1, 266], [9, 280], [18, 290], [28, 291.5], [38, 295], [48, 302], [60.5, 318], [72.5, 340], [81, 367], [86, 395], [88, 420], [88, 450, 79],
    [87.5, 480, 74], [87, 505, 66], [86, 540, 55], [85, 600, 41], [86, 640, 39], [88, 680, 46], [94, 715, 55], [106, 745, 62], [116, 775, 62], [121, 800, 59], [118, 825, 52], [105, 850, 38],
];
/** From her temple down its outer edge reaches back to her ear. That puts it 2 mm further out than it is drawn. */
const LOCK_OUT = [
    [1, 261.5], [18, 265], [36, 272], [55, 281], [73, 293], [87, 310], [98, 330], [107, 350], [113, 373], [116.5, 400], [118, 425, 36], [118, 450, 25],
    [117, 480, 16], [115.5, 505, 9], [112.5, 540, 1], [110, 600, -3], [109, 640, 2], [115, 680, 15], [122, 715, 31], [130, 745, 47], [133, 775, 51], [131, 800, 50], [126, 825, 45], [105, 850, 38],
];
/** Where the side drawing has those two edges: height, and how far before her middle. */
const LOCK_SIDE = [
    [1.226, 0.038, 0.038], [1.246, 0.052, 0.045], [1.266, 0.059, 0.050], [1.286, 0.062, 0.051], [1.306, 0.061, 0.047], [1.334, 0.055, 0.035], [1.362, 0.046, 0.021], [1.394, 0.036, 0.010], [1.426, 0.036, 0.000],
    [1.474, 0.034, -0.003], [1.502, 0.030, -0.004], [1.554, 0.030, -0.006], [1.586, 0.033, -0.0065], [1.618, 0.036, -0.004], [1.642, 0.0415, 0.003],
    [1.654, 0.0475, 0.009], [1.662, 0.0535, 0.015], [1.668, 0.0600, 0.021], [1.672, 0.0665, 0.026], [1.677, 0.0740, 0.033], [1.690, 0.0810, 0.052],
];
/** The middles of two fine strands that part from its edges and come back to them. */
const FINE_IN = [[89, 560], [87.5, 610], [86, 650], [85, 690], [87, 715], [94, 742], [101, 765], [106, 785], [109, 805]], FINE_OUT = [[106, 570], [107, 620], [109.5, 660], [118, 700], [129, 740], [132.5, 762], [135, 790], [136, 815]];

/** Millimetres, before `SLEEK`. The strand that lies along each edge of the curtain down to the shoulder, and the blue ones under it: their edge toward the front, and the hidden one. */
const SHOULDER = [[92, 1540, -52], [96, 1500, -54], [99.5, 1470, -56], [103, 1440, -61], [106, 1410, -70], [108, 1385, -82], [109.5, 1355, -95], [110, 1330, -104]];
const BLUE_FRONT = [[98, 1345, -103], [111, 1300, -118], [124, 1250, -120], [131, 1200, -124], [133, 1150, -127], [130, 1118, -127], [123, 1085, -127]];
const BLUE_BACK = [[84, 1345, -106], [100, 1300, -127], [116, 1250, -140], [128, 1200, -149], [132, 1150, -152], [130, 1118, -145], [123, 1085, -127]];

/** Bones for the hair that swings, in the bound pose: `hair0` to `hair6` down her back from her right to her left, `hair7` and `hair8` before her left and right shoulder. */
export function hairChains(): Chain[] {
    const out: Chain[] = RIBS.map((q, i) => ({ name: "hair" + String(i), parent: "Head", points: JOINTS.map((y) => toModel(drape(q, y))) }));
    for (const side of [1, -1]) { out.push({ name: side > 0 ? "hair7" : "hair8", parent: "Head", points: LOCK_LINE.map(([y, x, z]) => toModel(new Vector3(x * side, y, z))) }); }
    return out;
}

export async function buildHair(rig: Rig, to: Sculpt): Promise<void> {
    measureSkull();
    lay();
    await task.wait();
    const id = (name: string): number => { const k = rig.id.get(name); if (k === undefined) { throw new Error("no joint " + name); } return k; }, head = id("Head"), body = figureOf(rig).body;
    /** Shares a point out along one chain. */
    const down = (chain: number, joints: number[], y: number, share: number, load: Load): void => {
        let left = share;
        for (let k = joints.length - 2; k >= 0; k--) { const w = left * smoothstep(joints[k] + 0.045, joints[k] - 0.045, y); load.add(id(`hair${chain}_${k}`), w); left -= w; }
        load.add(head, left);
    };
    const swing = (q: number, y: number, load: Load): void => {
        let i = 0;
        while (i < RIBS.length - 2 && q > RIBS[i + 1]) { i += 1; }
        const f = clamp((q - RIBS[i]) / (RIBS[i + 1] - RIBS[i]), 0, 1);
        down(i, JOINTS, y, 1 - f, load); down(i + 1, JOINTS, y, f, load);
    };
    const firm = (_c: number, _t: number, _p: Vector3, load: Load): void => { load.add(head, 1); };

    /* ---------- a cap, so that nothing of her scalp ever shows ---------- */
    const HAIRLINE = [[0, 38], [40, 46], [52, 70], [62, 90], [72, 106], [84, 106], [93, 98], [106, 100], [113, 106], [124, 124], [140, 134], [180, 134]];
    const getCap=(a:number,f:number)=>{const d=new Vector3(Math.sin(f)*Math.sin(a),Math.cos(f),Math.sin(f)*Math.cos(a));return d.clone().multiplyScalar(skullReach(d)+.0042).add(MID);};
    // Move the lower edge of the existing scalp strip, not the colours of
    // the exposed skin. Its overlap with the rear curtains hides the old
    // angular wedge above the ear while keeping the projecting helix free.
    const capEnds=new Map<number,number>();
    function capEnd(c:number){if(capEnds.has(c))return capEnds.get(c)!;
     const a=c*Math.PI,neutral=table(HAIRLINE,Math.abs(c)*180)*DEG,pt=toModel(getCap(a,neutral));
     const w=roofWeight(pt.z)*smoothstep(.045,.066,Math.abs(pt.x));
     if(w<1.e-5){capEnds.set(c,neutral);return neutral;}
     let lo=neutral-18*DEG,hi=neutral+22*DEG;
     for(let i=0;i<17;i++){const f=.5*(lo+hi),p=toModel(getCap(a,f));if(p.y>helixRoof(p.z))lo=f;else hi=f;}
     const end=neutral+(lo-neutral)*w;capEnds.set(c,end);return end;
    }
    build(rig, to, {
        kind: CAP, across: steps(-1, 1, 160), along: steps(0, 1, 32), part: [[2, 3, 4], [2, 3, 4]], bend: 0, thick: 0.001, around: () => 0, hang: firm,
        face: (c,t)=>{const boundary=table(HAIRLINE,Math.abs(c)*180)*DEG,tail=capEnd(c)-boundary,f=Math.max(.5*DEG,boundary*t+tail*smoothstep(.62,1,t));return getCap(c*Math.PI,f);},
    });

    /* ---------- the curtain ---------- */
    const pixel = (q: number[]): number[] => { const y = (1984 - q[1]) * FULL, h = y * 1000; return [y, Math.asin(clamp((378 - q[0]) * FULL * 1000 / HALF(h), -1, 1)) / (ROUND(h) * DEG)]; };
    /** The two outer edges, as height and place. */
    const RIM = (side: number, tip: number[]): number[][] => { const [y, q] = pixel(tip); return [[y, q], [1.092, side * 0.80], [1.114, side * 0.955], [1.150, side], [1.300, side]]; };
    const edge = (list: number[][]): number[][] => list.map(pixel).reverse();
    for (let i = 0; i <= CUTS.length; i++) {
        const a = i === 0 ? RIM(1, [232, 766]) : edge([...CUTS[i - 1].shared, ...CUTS[i - 1].right]), b = i === CUTS.length ? RIM(-1, [518, 770]) : edge([...CUTS[i].shared, ...CUTS[i].left]), end = 1 + EAVES - a[0][0];
        const open = (k: number): number[] => k < 0 || k >= OPEN.length ? [0.94, 1.06, end] : [1 + EAVES - OPEN[k][0], 1 + EAVES - OPEN[k][1], end];
        const place = (c: number, t: number): number => { const y = EAVES - (t - 1); return mix(table(a, y), table(b, y), (c + 1) / 2); };
        const over = i % 2 === 0 ? 0.0012 : -0.0012, first = Math.min(OPEN[Math.max(0, i - 1)][0], OPEN[Math.min(OPEN.length - 1, i)][0]);
        // The points at her sides turn in toward her back.
        const curl = .001*form.hair.back.tipCurlMm * Math.abs(i - 4) / 4;
        build(rig, to, {
            kind: CURTAIN, across: WIDE, along: [...steps(0, 1, 19).slice(0, 19), ...steps(1, 1.15, (i===0||i===CUTS.length)?49:13).slice(0,-1), ...steps(1.15,1.24,8).slice(0,-1), ...steps(1.24, end, 22, 1.5)], part: [open(i - 1), open(i)], bend: 0.0075, thick: 0.007,
            face: (c, t) => fall(place(c, t), t), lift: (_c, t) => over * smoothstep(1 + EAVES - first, 1 + EAVES - first + 0.12, t) - curl * Math.pow(smoothstep(end - 0.16, end, t), 2),
            around: (c, t) => place(c, t) * 1.8, hang: (c, t, _p, load) => { swing(place(c, t), EAVES + 1 - t, load); },
        });
        await task.wait();
    }
    /* ---------- blue strands under it ---------- */
    for (const [mid, half, tip] of [[0.42, 0.17, 1.150], [0, 0.20, 1.125], [-0.42, 0.17, 1.140]]) {
        const end = 1 + EAVES - tip, place = (c: number, t: number): number => mid + c * half * (1 - Math.pow(smoothstep(end - 0.24, end, t), 1.4));
        build(rig, to, {
            kind: UNDER, across: SLIM, along: steps(1.06, end, 18, 1.3), part: [[1.06, 1.1, end], [1.06, 1.1, end]], bend: 0.005, thick: 0.004, lift: () => -0.014,
            face: (c, t) => fall(place(c, t), t), around: (c, t) => place(c, t) * 1.8, hang: (c, t, _p, load) => { swing(place(c, t), EAVES + 1 - t, load); },
        });
    }
    const mm = (p: number[], side: number): Vector3 => { const x = p[0] * SLEEK(p[1]) * side / 1000, y = p[1] / 1000; return new Vector3(x, y - longer(placeAt(x, y), y), p[2] / 1000); };
    /** A strand between two edges that hangs free. */
    const loose = (kind: number, a: Vector3[], b: Vector3[], count: number, bend: number, thick: number, around: (c: number) => number, hang: Strand["hang"], aside?: Strand["aside"], frontLock=false, rearWisp=false): void => {
        build(rig, to, { kind, aside, frontLock, rearWisp, across: SLIM, along: steps(0, 1, count, 1.2), part: [[0, 0.05, 1], [0, 0.05, 1]], bend, thick, around, hang, face: (c, t) => curve(a, t).lerp(curve(b, t), (c + 1) / 2) });
    };
    /** Edges of a strand from its middle, half its width at the top, and the way across. */
    const ribbon = (list: Vector3[], half: number, across: Vector3): Vector3[][] => [-1, 1].map((e) => list.map((p, i) => { const t = i / (list.length - 1); return p.clone().addScaledVector(across, e * half * Math.min(1, 0.04 + 3.5 * t) * Math.pow(1 - Math.pow(t, 2.2), 0.8)); }));
    for (const side of [1, -1]) {
        // The blue swings with just that part of the curtain which lies over it, or it would come through from behind.
        const q = 0.92 * side, hang: Strand["hang"] = (_c, _t, p, load) => { swing(q, p.y, load); }, under: Strand["hang"] = (_c, _t, p, load) => { swing(placeAt(p.x, p.y), p.y, load); };
        loose(UNDER, BLUE_FRONT.map((p) => mm(p, side)), BLUE_BACK.map((p) => mm(p, side)), 20, 0.004, 0.004, (c) => side * (2.0 - c * 0.1), under);
        const [a, b] = ribbon(SHOULDER.map((p) => mm(p, side)), 0.0055, new Vector3(0.75 * side, 0, 0.66).normalize());
        loose(SIDE, a, b, 18, 0.003, 0.004, () => 4, hang, undefined, false, true);
    }
    await task.wait();

    /* ---------- fringe ---------- */
    const ways = (list: Vector3[]): Vector3[] => list.map((p) => p.clone().sub(MID).normalize());
    /** Seen from the side her face is pressed back (`cheek` in toon.ts), and her fringe goes with it, to where the side drawing has it. */
    const aside = (p: Vector3): number[] => {
        const back = 0.001 * table([[0, 0], [12, 11], [24, 22], [48, 28], [69, 37], [93, 36], [108, 30]], Math.abs(p.x) * 1000)
            * table([[1.385, 0], [1.426, 0.10], [1.474, 0.36], [1.506, 0.58], [1.545, 0.90], [1.575, 1], [1.605, 0.96], [1.640, 0.55], [1.670, 0.12], [1.685, 0]], p.y);
        return [back, 0.001 * table([[0, 0], [8, 8], [25, 22], [45, 25], [62, 18], [80, 10]], Math.abs(p.x) * 1000) * smoothstep(1.680, 1.650, p.y)];
    };
    for (let i = 0; i + 1 < FRINGES.length; i++) {
        const cut=(j:number,wing:"left"|"right")=>{
            const c=FRINGES[j], spine=c.shared, branch=c[wing], fork=form.hair.partingOffsetsPx[j];
            const tip=form.hair.tipOffsetsPx[i];
            const shared=spine.map((q,k)=>{const w=smoothstep(.15,1,k/(spine.length-1));return [q[0]+w*fork[0],q[1]+w*fork[1]];});
            const split=branch.map((q,k)=>{const u=(k+1)/branch.length;return [q[0]+mix(fork[0],tip[0],u),q[1]+mix(fork[1],tip[1],u)];});
            return ways([...shared,...split].map(q=>spot(q,0)));
        };
        const left=cut(i,"right"),right=cut(i+1,"left");
        const face = (c:number,t:number):Vector3=>{
            const leaf=combLeaf(c,t,.56,form.hair.leaves[i]);
            const l=curve(left,t),r=curve(right,t);
            // Preserve the actual parent crown tangent where narrow roots merge.
            // A fixed millimetre crest on a 2mm-wide root creates a much steeper
            // fold than on the full-width free leaf. Limit the pre-split ridge
            // by the root's physical half-width, never by camera angle.
            const root=form.hair.centralRootSection;
            let gain=1;
            if(root.leafIds.includes(i+1)&&t<root.release[1]){
                const half=onHead(l,0).distanceTo(onHead(r,0))*.5;
                const section=form.hair.leaves[i],crest=section.ridgeMm*.001*Math.sin(Math.PI*t)**1.3;
                gain=rootReliefGain(half,crest,section.ridgeBias,1.65,root.maxSlope,t,root.release);
            }
            const p=onHead(l.lerp(r,(leaf.across+1)/2),leaf.ridge*gain);
            p.x+=leaf.sweep*gain;p.y-=leaf.drop;p.z+=leaf.advance;
            p.y+=fringeLift(t,form.hair.fringeLiftMm);
            // The outer lock is one connected surface from its actual parting.
            // Vary the same strip, not an extra intersecting ribbon. Its centre
            // line slopes monotonically toward the end and inherits cap depth.
            if(i===0||i===FRINGES.length-2){
                const k=smoothstep(.55,1,t);
                p.y-=k*form.hair.outerFringeDropMm*.001;
                p.z+=k*form.hair.outerFringeDepthMm*.001;
                p.x+=Math.sign(p.x)*k*form.hair.outerFringeSweepMm*.001;
            }
            return p;
        }, over = i % 2 === 0 ? -0.0010 : 0.0010;
        build(rig, to, {
            kind: FRINGE, guideId:i+1, across: WIDE, along: steps(0, 1, 34, 1.15), part: [[...COMB[i], 1], [...COMB[i + 1], 1]], bend:t=>0.0030*(1-.70*smoothstep(.60,1,t)), thick: 0.0030, face, lift: (_c, t) => over * smoothstep(0.4, 0.7, t),
            around: (c, t) => face(c, t).x * 10, hang: firm, aside,
        });
    }
    await task.wait();

    /* ---------- the locks before her ears ---------- */
    const way = new Vector3(), OFF = new Vector3();
    /** Lower down, where her chest falls back again, it hangs before it: this far at most it goes in there. */
    const SINK = 0.014;
    /** Lays what falls over her chest `gap` metres off her skin, drawn out of it or in to it, and lets it leave her neck in one curve. */
    const layOn = (f: Field, list: Vector3[], gap: number): Vector3[] => {
        const far = list.map((from) => {
            const p = from.clone();
            for (let k = 0; k < 8 && p.y < 1.44; k++) {
                const h = f(p.x, p.y, p.z);
                if (h >= gap) { break; }
                slope(f, p.x, p.y, p.z, way);
                p.addScaledVector(OFF.set(Math.sign(p.x) * 0.22, 0, 0.975), (gap - h) / Math.max(0.4, 0.22 * Math.abs(way.x) + 0.975 * way.z));
            }
            return p.distanceTo(from);
        });
        // What hangs before it goes back, straight back, so that it stays where it is seen from the front.
        const back = list.map((from, i) => {
            let z = from.z;
            for (let k = 0; k < 10 && far[i] === 0 && from.y < 1.40; k++) { z -= Math.max(0, f(from.x, from.y, z) - gap) * 0.7; }
            return Math.max(-SINK, z - from.z);
        });
        for (let turn = 0; turn < 12; turn++) {
            for (let i = 1; i + 1 < far.length; i++) { far[i] = Math.max(far[i], (far[i - 1] + far[i + 1]) / 2 - 0.0006); back[i] = Math.max(back[i], (back[i - 1] + back[i + 1]) / 2 - 0.0006); }
        }
        return list.map((p, i) => {
            p.addScaledVector(OFF.set(Math.sign(p.x) * 0.22, 0, 0.975), far[i]); p.z += back[i];
            // The tip nestles against the curve below.
            const off = Math.min(0.008, 0.5 * Math.max(0, f(p.x, p.y, p.z) - gap)) * smoothstep(1.310, 1.255, p.y);
            slope(f, p.x, p.y, p.z, way);
            return p.addScaledVector(way, -off);
        });
    };
    for (const side of [1, -1]) {
        const hang: Strand["hang"] = (_c, _t, p, load) => { down(side > 0 ? 7 : 8, LOCK_JOINTS, p.y, 1, load); };
        // Its root lies in the crown; from the hook on it stands off the fringe.
        const raise = (list: number[][], inner: boolean): Vector3[] => layOn(body, list.map((q, k) => { const p = spot(q, inner ? 0.0030 * smoothstep(2, 6, k) - 0.001 * (1 - smoothstep(0, 3, k)) : 0.0055 * smoothstep(2, 7, k)); p.x *= side; return p; }), 0.0075);
        const inner = raise(LOCK_IN, true), outer = raise(LOCK_OUT, false), iw = ways(inner), ow = ways(outer), ih = inner.map((p) => new Vector3(above(p), 0, 0)), oh = outer.map((p) => new Vector3(above(p), 0, 0)), on = 11 / 23;
        const face = (c: number, t: number): Vector3 => {
            const f = (taperLock(c,t,form.hair.lockWidth) + 1) / 2, hung = curve(inner, t).lerp(curve(outer, t), f), k = smoothstep(on + 0.10, on - 0.04, t);
            return k <= 0 ? hung : hung.lerp(onHead(curve(iw, t).lerp(curve(ow, t), f), mix(curve(ih, t).x, curve(oh, t).x, f)), k);
        };
        const yields = (p: Vector3, c: number): number[] => {
            const back = Math.max(0, p.z - mix(table(LOCK_SIDE, p.y, 1), table(LOCK_SIDE, p.y, 2), (c + 1) / 2) - 0.008 * smoothstep(1.42, 1.36, p.y)) * smoothstep(1.692, 1.672, p.y);
            return [back, mix(0.004 + 0.9 * back, 0.034, smoothstep(1.42, 1.47, p.y)) * smoothstep(1.692, 1.664, p.y)];
        };
        build(rig, to, {
            kind: SIDE, frontLock:true, across: WIDE, along: steps(0, 1, 56, 1.05), part: [[0.42, 0.52, 1], [0.42, 0.52, 1]], line: 0.06, bend: (t) => mix(0.0012, 0.0060, smoothstep(on + 0.06, on + 0.26, t)), thick: 0.009, face, lift: (c, t) => 0.0045 * (1 - c * c) * smoothstep(on - 0.05, on + 0.12, t),
            around: (c) => side > 0 ? c : c - 3, hang, aside: yields,
        });
        const rows = (list: Vector3[]): number[][] => list.slice(11).map((p) => [p.y, p.x, p.z]).reverse(), innerRows = rows(inner), outerRows = rows(outer);
        const fine = (list: number[][], edge: number[][], share: number, half: number, across: Vector3, at: number): void => {
            const free = list.map((q) => {
                // As far from the lock as they are drawn, wherever her chest has pushed that.
                const y = high(q[1]), from = share === 0 ? innerRows : outerRows;
                return new Vector3(table(from, y, 1) + (q[0] - table(edge.map((e) => [e[1], e[0]]), q[1])) * BUST * side, y, table(from, y, 2));
            });
            // Its root lies hidden inside the lock, and gives way like the part of it that it lies in, or it would come out in the side views.
            const inside = mix(share, 0.5, 0.6), root = high(list[1][1]), out = high(list[4][1]);
            const [a, b] = ribbon(layOn(body, free, 0.0065).map((p, k) => p.lerp(new Vector3(mix(table(innerRows, p.y, 1), table(outerRows, p.y, 1), inside) - 0.004 * side, p.y, mix(table(innerRows, p.y, 2), table(outerRows, p.y, 2), inside) - 0.003), smoothstep(4, 1, k))), half, across);
            loose(SIDE, a, b, 20, 0.002, 0.003, () => at, hang, (p) => yields(p, 2 * mix(inside, share, smoothstep(root, out, p.y)) - 1), true);
        };
        fine(FINE_IN, LOCK_IN, 0, 0.0030, new Vector3(0.86 * side, 0, -0.5).normalize(), 2);
        fine(FINE_OUT, LOCK_OUT, 1, 0.0028, new Vector3(0.6 * side, 0, -0.8).normalize(), 3);
        await task.wait();
    }
}
