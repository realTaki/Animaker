// Page side of glb_tiles.py: draws many small views of one or more GLB files into one canvas with the standard GLTFLoader.
// window.GLBS {name: base64}, window.TILES [{glb, yaw, pitch, at, half, look}], window.TILE_SIZE, window.COLUMNS
import * as THREE from 'three';
import { GLTFLoader } from 'three/examples/jsm/loaders/GLTFLoader.js';

const { GLBS, TILES, TILE_SIZE: size, COLUMNS: columns } = window;
const rows = Math.ceil(TILES.length / columns);
const renderer = new THREE.WebGLRenderer({ antialias: true, preserveDrawingBuffer: true });
renderer.setSize(size * columns, size * rows);
renderer.setScissorTest(true);
renderer.setClearColor(0xffffff);
document.body.style.margin = 0;
document.body.appendChild(renderer.domElement);

const load = name => new Promise((resolve, reject) => {
  new GLTFLoader().parse(Uint8Array.from(atob(GLBS[name]), c => c.charCodeAt(0)).buffer, '', resolve, reject);
});

function draw(tile, index, model) {
  const { yaw, pitch, at = [0, -0.5, 0], half = 0.62, look = 'paint' } = tile;
  const plain = look !== 'paint', scene = new THREE.Scene(), target = new THREE.Vector3(...at);
  scene.add(model, new THREE.HemisphereLight(0xffffff, plain ? 0x777777 : 0xffffff, plain ? 1.1 : 3.1));
  const turn = yaw * Math.PI / 180, rise = pitch * Math.PI / 180;
  const camera = new THREE.OrthographicCamera(-half, half, half, -half, 0.1, 10);
  camera.position.set(Math.sin(turn) * Math.cos(rise), Math.sin(rise), Math.cos(turn) * Math.cos(rise)).multiplyScalar(3).add(target);
  camera.lookAt(target);
  if (plain) {
    scene.overrideMaterial = new THREE.MeshStandardMaterial({ color: 0xe8dace, side: THREE.DoubleSide, wireframe: look === 'wire' });
    const light = new THREE.DirectionalLight(0xffffff, 2.4);
    light.position.set(-1.2, 1.5, 2).applyQuaternion(camera.quaternion).add(target);
    light.target.position.copy(target);
    scene.add(light, light.target);
  }
  const x = size * (index % columns), y = size * (rows - 1 - Math.floor(index / columns));
  renderer.setViewport(x, y, size, size);
  renderer.setScissor(x, y, size, size);
  renderer.render(scene, camera);
}

(async () => {
  const models = {};
  for (const name in GLBS) models[name] = (await load(name)).scene;
  TILES.forEach((tile, i) => draw(tile, i, models[tile.glb]));
  document.title = 'drawn';
})().catch(error => console.log('TILES FAILED ' + error));
