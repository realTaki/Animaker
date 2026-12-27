import {nasalOffset,nasalRestPoint,markNasalRest} from './nasal-rest';
import {authoredMalar} from './malar-rest';
import {fittedOralCage,oralRestPoint,paintIntegralLips} from './oral-rest';
import {nosePlane} from './nasal-plane';
import {artOrbitPoint} from './optical-rest';
import {authoredTemple} from './temporal-rest';
import * as T from 'three';
import {mergeGeometries} from 'three/addons/utils/BufferGeometryUtils.js';
import cage from '../profile/pilot-neutral-quads.json';
import profile from '../profile/pilot-fixed-orbit.json';
import form from '../profile/pilot-form.json';
import pinna from '../profile/pilot-pinna-cage.json';
import {pinnaRelief} from '../../../base/model/auricle';
import earRest from '../profile/pilot-ear-rest-chart.json';
import {controlField,evaluateCage} from '../../../base/model/editable-cage';
import {surfaceTransfer,extractTriangles} from '../../../base/model/surface-transfer';
/** Pilot adapter: authored neutral cage drives the skull, both physical
 * cavities, and the moving oral seam. The legacy witness supplies only joint
 * binding, artist skin channels and binding weights; integral ear pigment is intrinsic. No camera enters. */
export function pilotEditableHead(source:T.BufferGeometry,level:number){
 const uv=source.getAttribute('uv'),orig=source.index!,earTri:number[]=[];
 for(let i=0;i<orig.count;i+=3){const tr=[orig.getX(i),orig.getX(i+1),orig.getX(i+2)];if(tr.every(j=>uv.getX(j)>200))earTri.push(...tr);}
 // Apply the role's stationary rest sculpt on the true low-poly control
 // points, before subdividing; the charts keep their pre-sculpt edit space.
 const fitted={...cage,vertices:cage.vertices.map(p=>artOrbitPoint(...authoredTemple.point(p[0],p[1],p[2])))};
 const witness=evaluateCage(fitted,level),bound=witness.vertices;witness.geometry.dispose();
 // Transfer material/binding from the unedited witness. Only the sculpt and
 // its identically seated absolute mouth target use the edited rest.
 const cheeks={...fitted,vertices:fitted.vertices.map(authoredMalar)};
 const oralRest={...cheeks,vertices:fittedOralCage(cheeks.vertices,cage.loops['Oral.seam']).map(nasalRestPoint)};
 const ears=extractTriangles(source,earTri),{geometry:g,vertices:v,quads,realMeshEdgeLoops,regions}=evaluateCage(oralRest,level);
 const preNasal=markNasalRest(g,v,controlField(cage,level,cage.vertices.map((_,i)=>nasalOffset(i))));
 const lipDelta=new Map<number,number[]>(),group=cage.loops['Oral.seam'],mouth=profile.mouthTopology,h=mouth.radiusXmm*.001*.8515625,cy=1.4345+.038;
 for(let j=1;j<group.length;j++)for(let k=0;k<group[j].length;k++){
  const id=group[j][k],x=cage.vertices[id][0],night=cy-.00101*Math.min(1,(x/h)**2),orig=cage.vertices[group[0][k]];
  const lower=T.MathUtils.smoothstep(night-orig[1],-.002,.002),w=1-T.MathUtils.smoothstep(Math.abs(x)/h,.72,1.);
  lipDelta.set(id,[0,-mouth.editableMaximumOpeningMm*.001*lower*w*[0,.08,.26,.52,.94,1.,.94][j],0]);}
 const open=evaluateCage({...cheeks,vertices:cheeks.vertices.map(oralRestPoint).map(nasalRestPoint)},level,lipDelta),mk=open.geometry.getAttribute('position') as T.BufferAttribute;mk.name='Lips_part';g.morphAttributes.position=[mk];g.morphAttributes.normal=[open.geometry.getAttribute('normal')];
 const locate=surfaceTransfer(source,(i,l)=>l.getAttribute('uv').getX(i)<200);
 const integral=!!realMeshEdgeLoops['Auricle.L'];
 // Integrated ear pigment belongs to its own cartilage chart. Copying a
 // detached witness ear crosses its back/front projections near the root.
 const foot=form.ear,rest=new Map(Object.entries(earRest).map(([i,d])=>[+i,d]));
 const chart=controlField(cage,level,cage.vertices.map((p,i)=>{const d=rest.get(i),h=p[1]+(d?.[0]??0)-(.038+foot.center[1]);return [(p[2]+(d?.[1]??0)-foot.center[2]+foot.lean*h)/foot.width,h/foot.height];}));
 const earSkin=new T.Color('#e8cec1'),earPool=new T.Color(pinna.paint.recess),earWall=new T.Color(pinna.paint.shadow);
 const rgb=new T.Color();
 const aur=new Uint8Array(v.length);if(regions)for(let i=0;i<quads.length;i++){const a=regions[i].split(':');if(a[0].startsWith('Auricle.')&&(a[1]==='floor'||Number(a[1])>=2))for(const id of quads[i])aur[id]=1;}
 const channels=new Map<string,{a:T.BufferAttribute;values:number[]}>();
 for(const [key,av] of Object.entries(source.attributes))if(!['position','normal'].includes(key))channels.set(key,{a:av as T.BufferAttribute,values:[]});
 for(let i=0;i<v.length;i++){const link=locate(bound[i]);for(const [key,c] of channels){
  if(key==='skinIndex'){const id=link.ids[link.weights.indexOf(Math.max(...link.weights))];for(let j=0;j<c.a.itemSize;j++)c.values.push(c.a.getComponent(id,j));}
  else if(aur[i]&&key==='color'){
   const [ex,ey]=chart[i];
   const normal=g.getAttribute('normal'),owner=T.MathUtils.smoothstep(normal.getX(i)*Math.sign(v[i][0])+.25*normal.getZ(i),-.34,.42);
   const a=pinnaRelief(ex,ey,pinna);
   // A single connected warm bowl and a raised, lighter antihelix. The
   // backwards-facing rim stays skin; no reprojected strokes or free ink.
   const cup=Math.exp(-1.18*(((ex-.03)/.52)**2+((ey+.06)/.55)**2));
   rgb.copy(earSkin).lerp(earPool,owner*cup*pinna.paint.bowlUnderpaint).lerp(earWall,owner*cup*(1-.70*a.ridge)*pinna.paint.bowlEdgeUnderpaint);
   c.values.push(rgb.r,rgb.g,rgb.b);if(c.a.itemSize===4)c.values.push(.2);
  }else if(key==='color'){
   // Intrinsic local colour on the actual indexed nasal surface. No decal,
   // alpha sort, turning logic or view-specific substitute for the nose.
   const color=link.sample(key),mult=nosePlane(preNasal[i][0],preNasal[i][1],preNasal[i][2]);
   c.values.push(color[0]*mult[0],color[1]*mult[1],color[2]*mult[2],...color.slice(3));
  }else if(aur[i]&&key==='uv'){c.values.push(299+(v[i][2]-form.ear.center[2])*1000,(v[i][1]-.038)*1000);}
  else c.values.push(...link.sample(key));}}
 for(const [k,{values,a}] of channels)g.setAttribute(k,k==='skinIndex'?new T.Uint16BufferAttribute(values,a.itemSize):new T.Float32BufferAttribute(values,a.itemSize));
 const coords=chart.flatMap(p=>p.map(n=>Math.min(1.4,Math.max(-1.4,n))));
 g.setAttribute('uv1',new T.Float32BufferAttribute(coords,2));
 g.userData={restControlCount:cage.vertices.length,controlQuadCount:cage.faces.length,level,controlLandmarkLoops:cage.loops,realMeshEdgeLoops,semanticLoops:realMeshEdgeLoops,units:'metres'};
 paintIntegralLips(g,cage,level);
 return {skin:g,ears:integral?null:ears,vertices:v,quads};
}
/** Preview-only concatenation, preserving separate editability at export. */
export function combinedPilotHead(surface:T.BufferGeometry,level=1){
 const {skin,ears}=pilotEditableHead(surface,level);if(!ears){skin.setAttribute('earInkUV',skin.getAttribute('uv1'));skin.userData.editablePreview=true;return skin;}for(const k of ['position','normal'])ears.morphAttributes[k]=[ears.getAttribute(k)];const g=mergeGeometries([skin,ears]);if(!g)throw Error('Incompatible head and cartilage');
 g.userData={...skin.userData,editablePreview:true};return g;
}
