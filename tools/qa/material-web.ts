import * as T from "three";
import {createToonMaterial,defaultToonPalette} from "../../base/drawing/toon-program";
import {illustratedFill,penPass} from "../../base/drawing/illustration";
import {tone} from "../../base/drawing/paint-kinds";
const render=new T.WebGLRenderer({alpha:true,antialias:true,preserveDrawingBuffer:true});render.setSize(720,360);render.setClearColor(0,0);document.body.appendChild(render.domElement);
const scene=new T.Scene(),camera=new T.OrthographicCamera(-2.6,2.6,1.3,-1.3,.1,20);camera.position.set(0,0,6);
const hue=new T.Color("#b1b9b8");
for (let k=0;k<4;k++) {
 const geo=new T.SphereGeometry(.42,32,24),colors=[];for(let i=0;i<geo.attributes.position.count;i++)colors.push(hue.r,hue.g,hue.b,tone(k,.5));geo.setAttribute("color",new T.Float32BufferAttribute(colors,4));
 const m=new T.Mesh(geo,createToonMaterial());m.position.set((k-1.5)*1.16,.62,0);scene.add(m);
 const custom=createToonMaterial({palette:{...defaultToonPalette,skin:[.64,.72,.86],clothLight:[.75,.62,.5],hair:[.62,.80,.7],gear:[.91,.7,.62]}});
 const n=new T.Mesh(geo,custom);n.position.set(m.position.x,-.5,0);scene.add(n);
}
let pass=penPass(render,scene,camera);pass.size(720,360);
const ball=new T.Mesh(new T.SphereGeometry(.36,24,18),illustratedFill(new T.Color('#e2c5ac'),[.78,.72,.64]));
ball.position.set(0,0,.8);
function capture(which:string){ball.visible=which==='pen';if(ball.visible)scene.add(ball);else scene.remove(ball);if(which==='pen')pass.render();else render.render(scene,camera);return render.domElement.toDataURL();}
Object.assign(window,{materialFixture:{capture}});
import {physicalPenFixture} from './physical-pen-fixture';
Object.assign(window,{physicalPenFixture});
