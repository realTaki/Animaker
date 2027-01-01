'use strict';
const fs=require('node:fs'),path=require('node:path');
const R=__dirname,E=path.resolve(R,'../e27');
const {lab,save}=require(path.join(E,'upstream','face.cjs'));
const cfg=JSON.parse(fs.readFileSync(path.join(R,'candidate-config.json'),'utf8'));
const fit=JSON.parse(fs.readFileSync(path.join(E,'candidate','Fit.json'),'utf8'));
const allow=new Set(['maskTop','maskBack','temple','foreSet','chinSet']);
const out=path.join(R,'candidate');if(fs.existsSync(out))throw Error('candidate exists');
const t=performance.now(),m=lab.build(cfg.parameters,cfg.palette);
for(const k of Object.keys(fit.parameters)){if(!allow.has(k)&&m.p[k]!==fit.parameters[k])throw Error('Unexpected applied control '+k)}
for(const k of allow)if(Math.abs(m.p[k]-cfg.parameters[k])>1e-10)throw Error('Candidate parameter clamped '+k)
fs.mkdirSync(out);fs.writeFileSync(path.join(out,'Fit.json'),save.preset(m),{flag:'wx'});fs.writeFileSync(path.join(out,'Fit.glb'),save.glb(m),{flag:'wx'});fs.writeFileSync(path.join(out,'Fit.obj'),save.obj(m),{flag:'wx'});
const states={neutral:save.counts(m)};
for(const [name,k,v]of [['Blink','blink',.98],['Mouth_Open','mouthGap',.16]]){
 const q=lab.build({...m.p,[k]:v},m.palette,k==='mouthGap'?m:null);
 fs.writeFileSync(path.join(out,name+'.glb'),save.glb(q),{flag:'wx'});fs.writeFileSync(path.join(out,name+'.obj'),save.obj(q),{flag:'wx'});states[name]=save.counts(q);
}
const r={buildCount:3,scope:'Exact original procedural neutral and two separately exported parameter-state snapshots, not full official seatInk/10-key morph export or captured motion',states,applied:Object.fromEntries([...allow].map(k=>[k,m.p[k]])),wallSec:(performance.now()-t)/1000};
fs.writeFileSync(path.join(out,'states.json'),JSON.stringify(r,null,2),{flag:'wx'});console.log(JSON.stringify(r,null,2))

