import {Vector3} from 'three';

/** Give an already modelled ribbon a real, two-sided relief in its stable
 * local drawing/depth frame. Unlike offsetting the two surfaces separately
 * along each possibly steep ridge normal, corresponding vertices retain the
 * same in-plane footprint. Does not repair an already folded input sheet.
 * Supplied units are the caller's units. No camera or role binding.
 */
export function ribbonDepthShell(direction:Vector3){
    if(![direction.x,direction.y,direction.z].every(Number.isFinite)||direction.lengthSq()===0)
        throw Error('Expected a finite, nonzero local ribbon depth direction');
    const z=direction.clone().normalize();
    return (p:Vector3,relief:number,thickness:number):[Vector3,Vector3]=>{
        if(![p.x,p.y,p.z,relief,thickness].every(Number.isFinite)||thickness<0)
            throw Error('Expected a finite point and nonnegative physical thickness');
        const outer=p.clone(),inner=p.clone();
        for(const axis of ['x','y','z'] as const)if(z[axis]!==0){
            outer[axis]+=z[axis]*relief;inner[axis]=outer[axis]-z[axis]*thickness;
        }
        return [outer,inner];
    };
}
