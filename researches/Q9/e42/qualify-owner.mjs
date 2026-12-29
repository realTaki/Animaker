/** Source-qualification only: exact actual explicit owner lookup, no assignment. */
import fs from 'node:fs';import crypto from 'node:crypto';
import {makeRestWeightOwner} from '${ANIMAKE_HISTORICAL_REPO_ROOT}/base/model/rest-weight-owner.mjs';
const input=fs.readFileSync('private-owner-input.json');const p=JSON.parse(input),R={};
for(const [name,z]of Object.entries(p.shells)){
  const owner=makeRestWeightOwner({domain:z.domain,rows:z.owners});
  const seen=new Set();let max=0,min=Infinity,matched=0;
  for(const x of z.pairs){
    const q=owner.query({domain:z.domain,group:x.group,point:z.positions.slice(x.targetRow*3,x.targetRow*3+3),id:x.ownerId,maxDistance:p.maximumRawRestDistanceM});
    if(q.status!=='qualified'||q.ownerId!==x.ownerId||seen.has(x.targetRow))throw Error('unqualified native source lookup '+name);
    if(JSON.stringify(q.joints)!==JSON.stringify(z.joints.slice(x.ownerId*4,x.ownerId*4+4))||JSON.stringify(q.weights)!==JSON.stringify(z.weights.slice(x.ownerId*4,x.ownerId*4+4)))throw Error('owner raw mismatch');
    seen.add(x.targetRow);matched++;max=Math.max(max,q.distance);min=Math.min(min,q.distance);
  }
  R[name]={actualQualifiedExplicitSourceOwnerQueries:matched,actualSourceUniqueTargetRows:seen.size,actualMinDistanceMm:min*1000,actualMaxDistanceMm:max*1000,actualOwnerRawNativeSlotValuesMatch:true,actualNoAssignmentCalled:true};
}
fs.writeFileSync('qualification-owner.json',JSON.stringify({scope:'Source-only qualified actual bounded explicit owner-row lookups, no candidate assignment or edit',actualPrivateInputSHA256:crypto.createHash('sha256').update(input).digest('hex'),shells:R},null,2)+'\n');console.log(R);
