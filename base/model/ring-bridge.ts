import type {BufferGeometry} from 'three';
/** Bind an indexed rectangular wall to two finished boundary paths (not a
 * closed list with a repeated first ID). Curves may keep split material/UV
 * domains, but their coordinates coincide and their triangle windings oppose.
 * The caller supplies already co-registered geometry with the same units. */
export function bindFinalRingWall(wall:BufferGeometry,front:BufferGeometry,rear:BufferGeometry,
    frontIds:readonly number[],rearIds:readonly number[]){
    const w=wall.getAttribute('position'),a=front.getAttribute('position'),b=rear.getAttribute('position'),n=frontIds.length;
    if(!w||!a||!b||[w,a,b].some(p=>p.itemSize!==3))throw Error('Expected three-component positions');
    const levels=w.count/n;
    const valid=(ids:readonly number[],count:number)=>new Set(ids).size===ids.length&&ids.every(i=>Number.isInteger(i)&&i>=0&&i<count);
    if(n<2||rearIds.length!==n||!Number.isInteger(levels)||levels<2||!wall.index||
        !valid(frontIds,a.count)||!valid(rearIds,b.count)) throw Error('Incompatible finished boundary and wall dimensions');
    // One pass per chart; an internal two-face edge is never a valid rim.
    function directedBorder(g:BufferGeometry){
        const ix=g.index;if(!ix||ix.count%3)throw Error('Expected indexed triangle boundary');
        const table=new Map<string,number>();
        const key=(i:number,j:number)=>Math.min(i,j)+':'+Math.max(i,j);
        for(let k=0;k<ix.count;k+=3)for(let h=0;h<3;h++){
            const p=ix.getX(k+h),q=ix.getX(k+(h+1)%3),tag=key(p,q);
            table.set(tag,table.has(tag)?0:p<q?1:-1);
        }
        return (i:number,j:number)=>{const d=table.get(key(i,j));if(!d)throw Error('A bridge must attach to true one-face boundary edges');return i<j?d:-d;};
    }
    const fd=directedBorder(front),bd=directedBorder(rear),wd=directedBorder(wall),rearRow=(levels-1)*n;
    let reverse:boolean|undefined;
    for(let i=0;i<n-1;i++){
        const df=fd(frontIds[i],frontIds[i+1]),db=bd(rearIds[i],rearIds[i+1]),dw=wd(i,i+1),de=wd(rearRow+i,rearRow+i+1);
        if(df===db||dw===de)throw Error('Cap and wall ends must have opposite boundary winding');
        const local=df===dw;if(reverse!==undefined&&local!==reverse)throw Error('Twisted boundary path');reverse=local;
    }
    // Validate the complete domain before mutating, for safely rejected input.
    for(let i=0;i<n;i++)for(let h=0;h<3;h++)
        if(!Number.isFinite(a.getComponent(frontIds[i],h))||!Number.isFinite(b.getComponent(rearIds[i],h)))throw Error('Nonfinite finished rim');
    for(let j=0;j<levels;j++)for(let i=0;i<n;i++){
        const t=j/(levels-1),k=j*n+i;
        for(let h=0;h<3;h++){const u=a.getComponent(frontIds[i],h),v=b.getComponent(rearIds[i],h);w.setComponent(k,h,j===0?u:j===levels-1?v:u+(v-u)*t);}
    }
    if(reverse){const ix=wall.index;for(let i=0;i<ix.count;i+=3){const u=ix.getX(i+1);ix.setX(i+1,ix.getX(i+2));ix.setX(i+2,u);}ix.needsUpdate=true;}
    w.needsUpdate=true;wall.computeVertexNormals();wall.computeBoundingSphere();wall.computeBoundingBox();
}
