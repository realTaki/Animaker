import * as T from 'three';
import {GLTFLoader} from 'three/examples/jsm/loaders/GLTFLoader.js';
const cfg=window.CFG;
const stable=x=>Array.isArray(x)?x.map(stable):(x&&typeof x==='object'?Object.fromEntries(Object.keys(x).sort().map(k=>[k,stable(x[k])])):x);
const key=x=>JSON.stringify(stable(x)),equal=(a,b)=>key(a)===key(b),matkey=m=>{let j=m.toJSON();delete j.uuid;delete j.name;delete j.metadata;return key(j)};
const hash=async a=>[...new Uint8Array(await crypto.subtle.digest('SHA-256',a.buffer))].map(v=>v.toString(16).padStart(2,'0')).join('');
const load=b=>new Promise((y,n)=>new GLTFLoader().parse(Uint8Array.from(atob(b),v=>v.charCodeAt(0)).buffer,'',y,n));
function attrs(g){return Object.fromEntries(Object.entries(g.attributes).map(([k,a])=>[k,[a.array?.constructor?.name,a.itemSize,a.normalized===true,a.isInterleavedBufferAttribute===true,a.gpuType,a.usage]]))}
function runtimeMaterial(m){return {key:matkey(m),flags:[m.type,m.side,m.transparent,m.opacity,m.alphaTest,m.depthWrite,m.depthTest,m.blending,m.colorWrite,m.polygonOffset,m.polygonOffsetFactor,m.polygonOffsetUnits,m.wireframe,m.forceSinglePass,m.vertexColors,m.toneMapped,m.alphaHash,m.visible]}}
function sameMat(a,b){if(!equal(runtimeMaterial(a),runtimeMaterial(b)))return false;for(const k of Object.keys(a)){if(a[k]?.isTexture && a[k]!==b[k])return false;}return true}
function meshes(g){const result=[];g.scene.traverse(o=>{if(o.isMesh){const n=g.parser.associations.get(o)?.nodes;if(n===undefined)throw Error('no actual owner association');result.push({n,o})}});result.sort((a,b)=>a.n-b.n);if(new Set(result.map(x=>x.n)).size!==result.length)throw Error('not unique owner');return result}
function structuralRuntimeCompat(a,b){let x=a.o,y=b.o,s=x.skeleton,t=y.skeleton;
 return {
  sameParent:x.parent===y.parent,
  sameLocalAndWorldTransform:equal(x.matrix.toArray(),y.matrix.toArray())&&equal(x.matrixWorld.toArray(),y.matrixWorld.toArray()),
  exactSkinBindModeMatrix:!!s&&!!t&&x.bindMode===y.bindMode&&equal(x.bindMatrix.toArray(),y.bindMatrix.toArray())&&equal(x.bindMatrixInverse.toArray(),y.bindMatrixInverse.toArray()),
  sameActualBoneObjectDomain:!!s&&!!t&&s.bones.length===t.bones.length&&s.bones.every((bone,i)=>bone===t.bones[i])&&equal(s.boneInverses.map(x=>x.toArray()),t.boneInverses.map(x=>x.toArray())),
  exactSourceAttributeLayout:equal(attrs(x.geometry),attrs(y.geometry))&&Object.values(x.geometry.attributes).every(z=>!z.isInterleavedBufferAttribute)&&Object.values(y.geometry.attributes).every(z=>!z.isInterleavedBufferAttribute),
  exactOpaqueStockMaterial:sameMat(x.material,y.material)&&!x.material.transparent&&x.material.alphaTest===0&&x.material.opacity===1,
  noMorphOrChildRenderOrGroups:!Object.keys(x.geometry.morphAttributes).length&&!Object.keys(y.geometry.morphAttributes).length&&!x.morphTargetInfluences?.length&&!y.morphTargetInfluences?.length&&!x.children.length&&!y.children.length&&x.geometry.groups.length===0&&y.geometry.groups.length===0,
  exactRenderFlags:equal([x.layers.mask,x.renderOrder,x.visible,x.castShadow,x.receiveShadow,x.frustumCulled,x.geometry.drawRange.start,String(x.geometry.drawRange.count)],[y.layers.mask,y.renderOrder,y.visible,y.castShadow,y.receiveShadow,y.frustumCulled,y.geometry.drawRange.start,String(y.geometry.drawRange.count)])&&x.geometry.drawRange.start===0&&x.geometry.drawRange.count===Infinity&&x.visible===true&&y.visible===true
 }
}
(async()=>{
 const g=await load(cfg.asset);g.scene.updateMatrixWorld(true);const parts=meshes(g),by=new Map(parts.map(x=>[x.n,x]));const rows=[],all=[];
 for(const z of parts){const o=z.o,geo=o.geometry;if(!geo.index)throw Error('nonindexed actual source');all.push({node:z.n,actualName:o.name,actualV:geo.attributes.position.count,actualT:geo.index.count/3,actualOriginalGeometryIndexType:geo.index.array.constructor.name,actualOriginalAttrNames:Object.keys(geo.attributes),actualSkinned:!!o.isSkinnedMesh,actualVisible:o.visible,actualRawIndexU32SHA256:await hash(Uint32Array.from(geo.index.array))})}
 for(const group of cfg.groups){const zz=group.sourceOwners.map(v=>by.get(v.node));if(zz.some(v=>!v))throw Error('source grouping owner missing');const f=zz[0],tests=zz.map(z=>({node:z.n,...structuralRuntimeCompat(f,z)}));
  const ok=tests.every(v=>Object.entries(v).filter(([k])=>k!=='node').every(([,x])=>x===true));
  rows.push({groupID:group.groupID,actualMembers:zz.map(z=>z.n),actualRuntimeLayout:attrs(f.o.geometry),actualRuntimeMaterialType:f.o.material.type,actualRuntimeMaterialSide:f.o.material.side,actualRuntimeSkinBoneCount:f.o.skeleton?.bones.length??0,actualRuntimeSourceAllVerified:ok,actualSourceComparedFlagsByNode:tests,actualSourceMaterialSignatureWithoutLabel:runtimeMaterial(f.o.material),actualSourceParentLabel:f.o.parent?.name??'',actualSourceMatrixWorld:f.o.matrixWorld.toArray(),actualSourceBindMatrix:f.o.bindMatrix?.toArray(),actualSourceBindMatrixInverse:f.o.bindMatrixInverse?.toArray(),actualSourceBoundMode:f.o.bindMode,actualSourceGroupV:group.actualOriginalV,actualSourceGroupT:group.actualOriginalT});
 }
 window.RECEIPT={scope:'Stock Three GLTFLoader immutable actual source metadata, no geometry merge, candidate, animation poses or held cameras accessed. Actual same original native bone object identities, same material JSON/flags plus actual texture object identity, source geometry attributes noninterleaved and exact layouts, no morph or child and original source same render flags. Render-only structural candidates still prospective.',actualThreeRevision:T.REVISION,actualSourceOwnerCount:parts.length,actualSourceV:all.reduce((a,p)=>a+p.actualV,0),actualSourceT:all.reduce((a,p)=>a+p.actualT,0),actualOriginalSourceOwners:all,actualGroups:rows};document.title='READY'
})().catch(e=>{window.RECEIPT={error:String(e),stack:e.stack};document.title='FAILED';console.error(e)})
