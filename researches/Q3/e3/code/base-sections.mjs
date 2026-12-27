// Recovery of the original inline base-section receipt producer using actual
// authored role guides and the exact existing shared sweptRibbonData function.
// No receipt/role guide values embedded; compare regenerated rows to original external digest.
import {resolve,join} from 'node:path';
import {pathToFileURL} from 'node:url';
import {writeFile} from 'node:fs/promises';
const root=resolve(process.env.MANJU_ROLE_ROOT),role=resolve(process.env.MANJU_ROLE_DIR),D=resolve(process.env.MANJU_E3_WORKDIR);
const mod=p=>import(pathToFileURL(p).href);
const guides=(await import(pathToFileURL(join(role,'layered-hair-guides.json')).href,{with:{type:'json'}})).default;
const {sculptFringeGuide}=await mod(join(role,'fringe-sculpt.mjs'));
const {sweptRibbonData}=await mod(join(root,'base/neutral-study/swept-ribbon.mjs'));
const rows=guides.ribbons.map(original=>{
 const r=sculptFringeGuide(original,'observed67'),stations=r.layer==='outer'?36:r.layer==='inner'?26:28;
 const d=sweptRibbonData(r.rows,r.normal,{samples:stations,around:12,depth:r.depth});
 return {name:r.name,layer:r.layer,stations,guideRows:r.rows,requestedDepth:r.depth,sections:d.sections};
});
await writeFile(join(D,'hair-r85-base-section-receipt.json'),JSON.stringify(rows)+'\n');
