import * as T from 'three';
import assert from 'node:assert/strict';
import {makeBust} from '../../reference/manju/model.mjs';
const g=makeBust({shape:'sculpt',hair:false,clothes:true,connected:true});g.updateMatrixWorld(true);
const head=g.children.find(o=>o.name==='head'),p=head.geometry.attributes.position,idx=head.geometry.index.array;
assert.equal(g.children.some(o=>o.name==='neck and collarbone'),false,'No second separate neck');
assert.equal(p.count,151*141);
assert.equal(idx.length/3,150*140*2);
const adj=Array.from({length:p.count},()=>[]);
for(let i=0;i<idx.length;i+=3){let a=idx[i],b=idx[i+1],c=idx[i+2];adj[a].push(b,c);adj[b].push(a,c);adj[c].push(a,b)}
const visited=new Uint8Array(p.count),q=[0];visited[0]=1;let k=0;
for(;k<q.length;k++)for(const n of adj[q[k]])if(!visited[n]){visited[n]=1;q.push(n)}
assert.equal(q.length,p.count,'Every surface vertex connected through the indexed mesh');
let seam=0;const x=new T.Vector3(),y=new T.Vector3();
for(let j=0;j<141;j++){x.fromBufferAttribute(p,j*151);y.fromBufferAttribute(p,j*151+150);seam=Math.max(seam,x.distanceTo(y))}
assert(seam<1e-5);console.log({connectedVertices:p.count,triangles:idx.length/3,connectedComponents:1,seamMax:seam});
const ray=new T.Raycaster;
function points(obj,n){let a=obj.geometry.attributes.position,arr=[];for(let i=0;i<a.count;i+=Math.max(1,Math.floor(a.count/n)))arr.push(new T.Vector3().fromBufferAttribute(a,i).applyMatrix4(obj.matrixWorld));return arr}
for(const obj of g.children.filter(o=>o.name==='upper lip ink'||o.name.includes('sclera'))){
 let hits=[],missing=0;
 for(const v of points(obj,20)){ray.set(new T.Vector3(v.x,v.y,2),new T.Vector3(0,0,-1));let h=ray.intersectObject(head,true)[0];if(h)hits.push(v.z-h.point.z);else missing++}
 console.log({feature:obj.name,samples:hits.length,missing,min:Math.min(...hits),max:Math.max(...hits)});
 assert.equal(missing,0);assert(Math.min(...hits)>-.003&&Math.max(...hits)<.035)
}
for(const side of [-1,1]){
 const ear=g.children.find(o=>o.name===('sloped ear pinna '+side));let ds=[];
 for(const v of points(ear,65)){ray.set(new T.Vector3(side*2,v.y,v.z),new T.Vector3(-side,0,0));let h=ray.intersectObject(head,true)[0];if(h)ds.push(side*(v.x-h.point.x))}
 const embedded=ds.filter(t=>t<0).length,visible=ds.filter(t=>t>0).length;console.log({ear:side,embedded,visible,total:ds.length,min:Math.min(...ds),max:Math.max(...ds)});assert(embedded>0&&visible>0)
}
