import fs from 'node:fs';
import path from 'node:path';
import {createRequire} from 'node:module';
const R=process.argv[2],D=path.dirname(new URL(import.meta.url).pathname);
const require=createRequire(R+'/package.json');const {build}=require('esbuild');
const patches={};
function edit(rel,text,replacements){let before=text;const rows=[];for(const [a,b]of replacements){const n=text.split(a).length-1;if(n===0)throw Error(rel+' missing expected '+a);text=text.replaceAll(a,b);rows.push({original:a,replacement:b,occurrences:n});}patches[rel]=rows;return text;}
const entry=`
import {Vector3,Quaternion} from "three";
import fs from "node:fs";
import {skeleton} from "./tasks/pilot/pose/bones";
import {buildRig,kneeChains} from "./tasks/pilot/pose/rig";
import {figureOf,flesh,bodyProfile} from "./tasks/pilot/model/figure";
import {buildCoat,coatChains} from "./tasks/pilot/cloth/coat";
import {buildTorso} from "./tasks/pilot/cloth/torso";
import {buildTrousers,trousersOf} from "./tasks/pilot/cloth/trousers";
import {buildBelt} from "./tasks/pilot/cloth/belt";
import {buildPads} from "./tasks/pilot/cloth/pads";
import {buildBoots} from "./tasks/pilot/cloth/boots";
import {Sculpt} from "./base/model/sculpt";
let sk=skeleton(),chains=[...coatChains(),...kneeChains(),...[-1,1].map(s=>({name:s<0?'NewHairR':'NewHairL',parent:'Head',points:[new Vector3(s*.055,1.44,-.065),new Vector3(s*.075,1.19,-.10)]}))];
let rig=buildRig(sk.root,sk.bones,chains),fig=figureOf(rig),data=[],timing={},inventory={}; 
let stamps=[];const orig=Sculpt.prototype.stamp;Sculpt.prototype.stamp=function(source,...args){let start=this.index.length,off=this.position.length/3;orig.call(this,source,...args);stamps.push({start,stop:this.index.length,vertices:this.position.length/3-off,triangles:(this.index.length-start)/3,source:new Error().stack.split('\\n').slice(2,7).map(x=>x.trim())});};
function out(group,s){const g=s.geometry(true),a=g.attributes;data.push({name:group,P:Array.from(a.position.array),N:Array.from(a.normal.array),UV:Array.from(a.uv.array),C:Array.from(a.color.array),J:Array.from(a.skinIndex.array),W:Array.from(a.skinWeight.array),I:Array.from(g.index.array)});console.log(group,g.index.count/3);}
async function stage(name,fn){const s=new Sculpt(rig.segments),t=performance.now();stamps=[];await fn(s);out(name,s);inventory[name]=stamps;timing[name]=(performance.now()-t)/1e3;}
await stage('Torso · measured body, top, harness, articulated gloves',s=>buildTorso(rig,fig,s));
let t=trousersOf(rig,fig);
await stage('Trousers · measured hip and leg field',s=>buildTrousers(rig,fig,t,s));
await stage('Utility waist belt',s=>buildBelt(rig,t,s));
await stage('Knee armor',s=>buildPads(t,s));
await stage('Boots · toe and ankle pattern',s=>buildBoots(rig,s));
await stage('Long coat · lapel, open panel, cuffs and sleeves',s=>buildCoat(rig,fig,s));
sk.root.updateMatrixWorld(true);
let id=new Map(rig.joints.map((b,i)=>[b,i]));
const bones=rig.joints.map((b,i)=>({name:b.name,parent:id.get(b.parent)??null,translation:b.position.toArray(),rotation:b.quaternion.toArray(),scale:b.scale.toArray(),world:b.getWorldPosition(new Vector3()).toArray(),worldRotation:b.getWorldQuaternion(new Quaternion()).toArray(),inverseBind:rig.inverses[i].elements}));
const neck=[];
for(let y of [1.415,1.425,1.435,1.445,1.455,1.465,1.475]){let row=[];for(let u=0;u<32;u++){let a=u*Math.PI*2/32,p=new Vector3(Math.sin(a)*.034,y,-.012+Math.cos(a)*.034);row.push(fig.settle(p,0).toArray());}neck.push({y,points:row});}
fs.writeFileSync(process.argv[2],JSON.stringify({meshes:data,bones,timing,inventory,neck,profile:bodyProfile,source:'Actual Pilot canonical measured field + existing clothing functions, regenerated at reduced sampling; no historical native mesh transfer; combat prop not built.'}));
`;
await build({absWorkingDir:R,stdin:{contents:entry,resolveDir:R,sourcefile:'role-round2-body.ts',loader:'ts'},bundle:true,platform:'node',target:'node22',format:'esm',outfile:D+'/stage/body-run.mjs',loader:{'.png':'dataurl'},logLevel:'warning',plugins:[{name:'local-body-sampling',setup(ctx){for(const [filter,file]of [[/^clay$/,'tasks/pilot/preview/compat.ts'],[/^clay\/modeling$/,'base/web/modeling.ts'],[/^\.\/shader-host$/,'base/web/shader-host.ts']])ctx.onResolve({filter},()=>({path:path.join(R,file)}));
ctx.onLoad({filter:/\.ts$/},args=>{let rel=path.relative(R,args.path);const rep={
'base/model/hand.ts':[['0.0027), n = new Vector3()','0.0051), n = new Vector3()']],
'tasks/pilot/cloth/torso.ts':[['0.0072);','0.0190);'],['0.0094);','0.0200);'],['0.0130);','0.0200);'],['0.0090),','0.0200),'],['hem(edge, 0.0015, 0.006, 5)','hem(edge, 0.0015, 0.012, 3)']],
'tasks/pilot/cloth/trousers.ts':[['0.0085);','0.0185);'],['grid(72, 5,','grid(36, 5,']],
'tasks/pilot/cloth/coat.ts':[['const NU = 50, NV = 46','const NU = 15, NV = 15'],['const NU = 88, NV = 14','const NU = 30, NV = 7'],['NU = 44, NV = 42, box','NU = 18, NV = 14, box'],['const NU = 48, hang','const NU = 20, hang'],['grid(NU, 22,','grid(NU, 12,'],['cloth(62, 6,','cloth(32, 6,'],['sides(62, 6,','sides(32, 6,'],['cloth(26, 9,','cloth(14, 6,'],['cloth(8, 20,','cloth(5, 12,'],['sides(8, 20,','sides(5, 12,'],['cloth(6, 14,','cloth(4, 9,'],['cloth(30, 6,','cloth(16, 4,'],['sides(30, 6,','sides(16, 4,'],['cloth(28, 4,','cloth(16, 3,'],['1.095, 1.095, 0, 44','1.095, 1.095, 0, 24'],['1.075, 1.075, 0.0016, 40','1.075, 1.075, 0.0016, 22']],
'base/web/modeling.ts':[['Math.max(12, n * 3)','Math.max(7, Math.round(n * 1.2))'],['let resolution = 20','let resolution = 12'],['Math.max(10, path.points.length * 5)','Math.max(5, Math.ceil(path.points.length * 1.35))'],['t / 2, 10, resolution','t / 2, 4, resolution'],['Math.max(p.length * 3, resolution)','Math.max(p.length * 2, resolution)']],
'tasks/pilot/model/wrap.ts':[['(m: Stamp, axis: number, step: number): Stamp {','(m: Stamp, axis: number, step: number): Stamp { step*=2.10;']],
'tasks/pilot/cloth/boots.ts':[['const NU = 24, NV = 16','const NU = 16, NV = 10'],['uv: number[] = [], NU = 40;','uv: number[] = [], NU = 24;'],['i <= 15; i++) { at.push(SHAFT_LONG + FAN * i / 15);','i <= 9; i++) { at.push(SHAFT_LONG + FAN * i / 9);'],['i <= 11; i++) { at.push(SHAFT_LONG + FAN + (TOE - 0.0605) * Math.sin(i / 11','i <= 7; i++) { at.push(SHAFT_LONG + FAN + (TOE - 0.0605) * Math.sin(i / 7'],['slowly(40, 2,','slowly(24, 2,'],['shell(14, 16,','shell(9, 10,']],
'tasks/pilot/cloth/harness.ts':[['shell(64, 2,','shell(36, 2,'],['shell(4, 60,','shell(4, 34,']],

};if(!rep[rel])return;let raw=fs.readFileSync(args.path,'utf8');return{contents:edit(rel,raw,rep[rel]),loader:'ts'};});}}]});
fs.writeFileSync(D+'/stage/body-sampling-adapter.json',JSON.stringify(patches,null,2));
