import {readFileSync} from 'node:fs';import assert from 'node:assert/strict';
const f=process.argv[2]??'dist/anime-pilot-quad.glb',b=readFileSync(f);assert.equal(b.readUInt32LE(8),b.length);
const j=b.readUInt32LE(12),g=JSON.parse(b.subarray(20,20+j).toString()),data=b.subarray(28+j);
function array(id){const a=g.accessors[id],v=g.bufferViews[a.bufferView],c={5123:[2,'readUInt16LE'],5125:[4,'readUInt32LE'],5126:[4,'readFloatLE'],5121:[1,'readUInt8']}[a.componentType],n={SCALAR:1,VEC2:2,VEC3:3,VEC4:4}[a.type];assert(c&&n);return Array.from({length:a.count},(_,i)=>Array.from({length:n},(_,k)=>data[c[1]]((v.byteOffset??0)+(a.byteOffset??0)+i*(v.byteStride??n*c[0])+k*c[0])));}
const face=g.nodes.find(n=>n.name==='Face'),mesh=g.meshes[face.mesh],p=mesh.primitives[0],extras=p.extras;
const tri=array(p.indices).flat(),edges=new Map(),key=(a,b)=>a<b?a+':'+b:b+':'+a;
for(let i=0;i<tri.length;i+=3)for(let k=0;k<3;k++){const x=key(tri[i+k],tri[i+(k+1)%3]);edges.set(x,(edges.get(x)??0)+1);}
for(const n of edges.values())assert.equal(n,2,'Open/non-manifold triangle shell');
const pos=array(p.attributes.POSITION);assert.equal(pos.length-edges.size+tri.length/3,2);
const {realMeshEdgeLoops:rl,controlLandmarkLoops:cl,level,restControlCount}=extras;assert(Object.keys(cl).length>=4);
for(const k of Object.keys(cl)){assert.equal(cl[k].length,rl[k].length);
 for(let j=0;j<rl[k].length;j++){const loop=rl[k][j],ctl=cl[k][j];assert.equal(loop.length,ctl.length*2**level);for(let i=0;i<loop.length;i++){assert.equal(edges.get(key(loop[i],loop[(i+1)%loop.length])),2);if(i%2**level===0)assert.equal(loop[i],ctl[i/2**level]);}}}
assert.deepEqual(mesh.extras.targetNames,['Lips_part']);const mp=array(p.targets[0].POSITION);
assert(Math.max(...mp.map(row=>-row[1]))>.002);for(const w of array(p.attributes.WEIGHTS_0))assert(Math.abs(w.reduce((a,b)=>a+b,0)-1)<1e-4);
const ids=g.nodes.filter(n=>n.extras?.role==='Sclera and fixed iris');assert.equal(ids.length,2);
for(const n of ids){const p=g.meshes[n.mesh].primitives[0],m=g.materials[p.material],tex=g.textures[m.pbrMetallicRoughness.baseColorTexture.index];assert.equal(g.images[tex.source].mimeType,'image/png');assert(p.attributes.TEXCOORD_1!==undefined);}
const hairNode=g.nodes.find(n=>n.name==='Hair'),hair=g.meshes[hairNode.mesh].primitives[0],brush=g.materials[hair.material].pbrMetallicRoughness.baseColorTexture;
assert.equal(brush.texCoord,1);assert(hair.attributes.TEXCOORD_0!==undefined);assert(hair.attributes.TEXCOORD_1!==undefined);assert.equal(g.accessors[hair.attributes.TEXCOORD_1].count,g.accessors[hair.attributes.POSITION].count);assert.equal(g.images[g.textures[brush.index].source].mimeType,'image/png');
const skin=g.skins[face.skin];assert(skin.joints.some(j=>g.nodes[j].name==='Head'));assert(g.animations.length>=29);console.log(JSON.stringify({controlPoints:restControlCount,level,realVertices:pos.length,quadChartEuler:2,realWeldedRings:Object.values(rl).reduce((a,r)=>a+r.length,0),optics:2,animations:g.animations.length}));
