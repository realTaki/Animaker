import fs from 'node:fs';import path from 'node:path';import { fileURLToPath,pathToFileURL } from 'node:url';
const D=path.dirname(fileURLToPath(import.meta.url)),repo=process.env.E3_REPO;
const { edgeSheet }=await import(pathToFileURL(path.join(repo,'base/garments/edge-sheet.mjs')));
const G=JSON.parse(fs.readFileSync(path.join(D,'guides.json'),'utf8'));
for(const [role,g] of Object.entries(G)){
 for(const [arm,folds,depth] of [['B',0,0],['C',3,.015]]){
  const out=edgeSheet(g.innerBorderLeft,g.innerBorderRight,{outward:g.outward,across:g.nu,down:g.nv,bulge:0,folds,depth,phase:0,thickness:g.thickness,avoid:g.avoid,gap:.006});
  fs.writeFileSync(path.join(D,role+'-'+arm+'-edge-native.json'),JSON.stringify(out)+'\n');
  console.log(role,arm,out.vertices.length,out.faces.length,out.innerCount);
 }
}
