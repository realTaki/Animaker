import assert from 'node:assert/strict';import * as T from 'three';
import {insertRingPatch,compactMesh,topologyReport,subdivisionLabels} from '../../base/neutral-study/semantic-patch.mjs';
import {subdivideMesh} from '../../base/neutral-study/subdivide-quad.mjs';
import {closeSurfaceVolume} from '../../base/neutral-study/closed-volume.mjs';
import {bakePortableBackfaces} from '../../base/neutral-study/glb-compat.mjs';
const vertices=[];for(let y=0;y<4;y++)for(let x=0;x<4;x++)vertices.push([x,y,0]);const faces=[];for(let y=0;y<3;y++)for(let x=0;x<3;x++){const i=y*4+x;faces.push([i,i+1,i+5,i+4])}
const disk={vertices,faces,labels:vertices.map((_,i)=>String(i))};
let a=insertRingPatch(disk,[4],'aperture',b=>[b.map(p=>[(p[0]-1.5)*.6+1.5,(p[1]-1.5)*.6+1.5,-.1])]);a=compactMesh(a);const m=topologyReport(a);assert.equal(m.components,1);assert.equal(m.nonManifold,0);assert.equal(m.misoriented,0);assert.deepEqual(m.boundaryLoops.map(b=>b.count).sort((a,b)=>a-b),[4,12]);
const hi=subdivideMesh(a);hi.labels=subdivisionLabels(a);assert.equal(hi.vertices.length,hi.labels.length);assert.deepEqual(topologyReport(hi).boundaryLoops.map(b=>b.count).sort((a,b)=>a-b),[8,24]);
const s=closeSurfaceVolume([[0,0,0],[1,0,0],[1,1,0],[0,1,0]],[[0,1,2],[0,2,3]],{depth:.05});const q=topologyReport(s);assert.equal(q.boundaryLoops.length,0);assert.equal(q.nonManifold,0);assert.equal(q.misoriented,0);assert.equal(q.components,1);
const g=new T.BufferGeometry().setAttribute('position',new T.Float32BufferAttribute([0,0,0,1,0,0,0,1,0],3));g.setIndex([0,1,2]);g.computeVertexNormals();const r=new T.Group(),b=new T.Mesh(g,new T.MeshBasicMaterial({side:T.BackSide})),f=new T.Mesh(g,new T.MeshBasicMaterial({side:T.FrontSide}));r.add(b,f);assert.equal(bakePortableBackfaces(r),1);assert.deepEqual([...b.geometry.index.array],[0,2,1]);assert.equal(b.material.side,T.FrontSide);assert.equal(b.geometry.attributes.normal.getZ(0),-1);assert.deepEqual([...f.geometry.index.array],[0,1,2]);assert.equal(f.geometry.attributes.normal.getZ(0),1);
console.log('Generic patch, physical closed shell and standard glTF opposite-winding tests passed')
