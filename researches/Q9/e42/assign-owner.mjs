/** Exact canonical owner helper once for actual source legal native rows only. */
import fs from 'node:fs';import crypto from 'node:crypto';import {makeRestWeightOwner,assignPairedBoundaryWeights} from '${ANIMAKE_HISTORICAL_REPO_ROOT}/base/model/rest-weight-owner.mjs';
const raw=fs.readFileSync('private-owner-input.json'),p=JSON.parse(raw),R={};const hash=b=>crypto.createHash('sha256').update(b).digest('hex');
fs.mkdirSync('private-native-assignment',{recursive:false});
for(const [n,z]of Object.entries(p.shells)){
  const owner=makeRestWeightOwner({domain:z.domain,rows:z.owners});const P=Float32Array.from(z.positions),J=Uint16Array.from(z.joints),W=Float32Array.from(z.weights);
  const v=assignPairedBoundaryWeights({domain:z.domain,positions:P,joints:J,weights:W},owner,z.pairs,{maxDistance:p.maximumRawRestDistanceM});
  if(v.status!=='qualified'||v.assignedRows!==z.pairs.length)throw Error('native helper rejected '+n);
  for(const q of z.pairs){
    for(let j=0;j<4;j++){if(!Object.is(v.joints[q.targetRow*4+j],J[q.ownerId*4+j])||!Object.is(v.weights[q.targetRow*4+j],W[q.ownerId*4+j]))throw Error('paired slot differs');}
  }
  for(const i of z.exteriorRawIDs)for(let j=0;j<4;j++)if(!Object.is(v.joints[i*4+j],J[i*4+j])||!Object.is(v.weights[i*4+j],W[i*4+j]))throw Error('protected original exterior changed');
  const jb=Buffer.from(v.joints.buffer),wb=Buffer.from(v.weights.buffer);
  const stem=n.includes(' l/')?'left':'right';fs.writeFileSync('private-native-assignment/'+stem+'-J.bin',jb);fs.writeFileSync('private-native-assignment/'+stem+'-W.bin',wb);
  R[n]={actualHelperStatus:v.status,actualAssignedRows:v.assignedRows,actualRawChangedRows:v.changedRows,actualExactOwnerSlotsCopied:true,actualProtectedExteriorSlotsExact:true,actualJointArraySHA256:hash(jb),actualWeightArraySHA256:hash(wb),actualJointBytes:jb.length,actualWeightBytes:wb.length,actualMaxQualifiedPairDistanceMm:Math.max(...v.rows.map(r=>r.distance))*1000};
}
fs.writeFileSync('assignment-receipt.json',JSON.stringify({scope:'Canonical actual owner explicit ID bounded slot-only native helper; original P/I/UV/N/rig unchanged outside',actualPrivateSourceInputSHA256:hash(raw),shells:R},null,2)+'\n');console.log(R);
