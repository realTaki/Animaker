import assert from 'node:assert/strict';
import {Mesh} from 'three';
import {subdivideMesh} from '../../base/neutral-study/subdivide-quad.mjs';
import {geometryFromVertices,separateIndexedSurface} from '../../base/neutral-study/indexed-surface.mjs';
import {projectedSampler} from '../../base/neutral-study/projected-anchor.mjs';
// A pure editable quad cage, with real open boundary.
const v=[[-1,-1,2],[1,-1,2],[1,1,2],[-1,1,2]], f=[[0,1,2,3]];
const m=subdivideMesh({vertices:v,faces:f});assert.equal(m.vertices.length,9);assert.equal(m.faces.length,4);
const edges=new Map();for(const q of m.faces)for(let i=0;i<q.length;i++){const e=[q[i],q[(i+1)%q.length]].sort().join(',');edges.set(e,(edges.get(e)??0)+1)}
assert.equal([...edges.values()].filter(c=>c===1).length,8);
assert.throws(()=>subdivideMesh({vertices:v,faces:[f[0],f[0],f[0]]}),/nonmanifold/);
const topology={vertexCount:4,indices:[0,1,2,0,2,3],uv:[0,0,1,0,1,1,0,1]};
const g=geometryFromVertices(topology,v.flat());const s=separateIndexedSurface(new Mesh(g));assert.deepEqual(s.topology.indices,topology.indices);assert.deepEqual(s.topology.uv,topology.uv);
const edited=v.map(([x,y,z])=>[x*.9,y,z+.2]);const h=geometryFromVertices(s.topology,edited.flat());
assert.deepEqual([...h.index.array],[...g.index.array]);assert.deepEqual([...h.attributes.uv.array],[...g.attributes.uv.array]);
assert.equal(projectedSampler(g)(0,0),2);assert(Math.abs(projectedSampler(h)(0,0)-2.2)<1e-6);assert.equal(projectedSampler(g)(2,0),null);
assert.throws(()=>geometryFromVertices(topology,[0,0,0]),/slot mismatch/);
console.log('Shared explicit quad fixture: preserved open boundary, rejected non-manifold edge, vertex/UV correspondence, fixed-axis physical attachment.');
