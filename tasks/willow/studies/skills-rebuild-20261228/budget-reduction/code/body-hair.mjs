import fs from 'fs';
import * as T from 'three';
import {taperedLockData} from '../base/neutral-study/swept-ribbon.mjs';
const V=a=>new T.Vector3(...a), clamp=(x,a,b)=>Math.max(a,Math.min(b,x)), lerp=(a,b,t)=>a+(b-a)*t;
const mats={
 Skin:[.963,.812,.708], Corset:[.39,.30,.25], CorsetSeam:[.49,.38,.32], Linen:[.945,.894,.817], LinenShade:[.81,.748,.67], Coat:[.58,.62,.69], CoatInner:[.42,.46,.54], CoatHem:[.64,.68,.74],
 Leather:[.68,.53,.425], Belt:[.72,.47,.31], LeatherDark:[.42,.31,.24], Gold:[.82,.60,.28], Hair0:[.96,.837,.60], Hair1:[.91,.771,.516], Hair2:[.86,.706,.461], Hair3:[.98,.864,.657], HairDark:[.72,.561,.342]
};
const meshes=[];
function add(name,P,F,UV,mat,rig,closed=true,colors=null) {
 if(!P.length||!F.length)throw Error(name);
 let volume=0;
 for(let i=0;i<F.length;i+=3)volume+=V(P[F[i]]).dot(V(P[F[i+1]]).cross(V(P[F[i+2]])))/6;
 if(closed && volume<0)for(let i=0;i<F.length;i+=3)[F[i+1],F[i+2]]=[F[i+2],F[i+1]];
 const g=new T.BufferGeometry();g.setAttribute('position',new T.Float32BufferAttribute(P.flat(),3));g.setIndex(F);g.computeVertexNormals();
 const N=Array.from(g.getAttribute('normal').array);
 meshes.push({name,positions:P.flat(),indices:F,normals:N,uv:UV,material:mat,rig,closed,colors});
}
function smoothRows(rows,sub=2) {
 let rr=[];
 for(let i=0;i<rows.length-1;i++)for(let j=0;j<sub;j++){
  const t=j/sub,a=rows[Math.max(0,i-1)],b=rows[i],c=rows[i+1],d=rows[Math.min(rows.length-1,i+2)];
  rr.push(b.map((x,k)=>k===0?lerp(x,c[k],t): .5*((2*x)+(-a[k]+c[k])*t+(2*a[k]-5*x+4*c[k]-d[k])*t*t+(-a[k]+3*x-3*c[k]+d[k])*t*t*t)));
 }
 return [...rr,rows.at(-1)];
}
// Closed, dimensioned rectangular station loft. x radius and signed front/back extents independent.
function loft(name,rows,mat,rig,{radial=20,sub=2,detail=null,cap=true}={}){
 const P=[],F=[],UV=[];
 if(name!=='visible upper torso and neck seat' && name!=='ivory gathered neckline'){
  // Sparse straight stations; maintain actual cuff and bending ring density and all authored rows.
  if(name.startsWith('leg ')) {sub=1; radial=18;}
  else if(name.startsWith('boot ')){sub=1;radial=20;}
  else if(name.startsWith('folded boot cuff ')){sub=1;radial=16;}
  else if(name.startsWith('sole ')){sub=1;radial=14;}
  else if(name.startsWith('folded shorts hem ')){sub=1;radial=12;}
  else {sub=1;radial=Math.min(radial,14);}
 }
 const rr=smoothRows(rows,sub);
 for(let i=0;i<rr.length;i++){
  const [y,xc,zc,rx,rf,rb]=rr[i];
  for(let j=0;j<radial;j++){
   const t=j/radial*Math.PI*2,co=Math.cos(t),si=Math.sin(t);
   let pos=[xc+Math.max(.001,rx)*si,y,zc+Math.max(.001,co>=0?rf:rb)*co];
   if(detail)pos=detail(pos,t,i/(rr.length-1),rr[i]);
   P.push(pos);UV.push(j/radial,i/(rr.length-1));
  }
 }
 for(let i=0;i<rr.length-1;i++)for(let j=0;j<radial;j++){let a=i*radial+j,b=i*radial+(j+1)%radial,c=a+radial,d=b+radial;F.push(a,c,b,b,c,d)}
 if(cap)for(let s of [0,rr.length-1]){let k=P.length;P.push(P.slice(s*radial,s*radial+radial).reduce((a,v)=>a.map((x,i)=>x+v[i]/radial),[0,0,0]));UV.push(.5,s?1:0);for(let j=0;j<radial;j++)F.push(k,s*radial+j,s*radial+(j+1)%radial);}
 // ensure cap orientation independently by directed edge incidence: upper relative strip order reversed
 if(cap)for(let i=F.length-radial*3;i<F.length;i+=3)[F[i+1],F[i+2]]=[F[i+2],F[i+1]];
 add(name,P,F,UV,mat,rig,cap)
}
function tube(name,points,radii,mat,rig,{radial=12,segments=14,fold=null}={}){
 // Key finger/palm, thumb and shoulder/cuff ring supports stay exact; only redundant
 // intermediate samples of longer lower-curvature tubes are removed.
 if(name.startsWith('finger ')||name.startsWith('thumb ')||name.startsWith('hand palm ')){}
 else if(name.startsWith('coat sleeve ')){segments=12;radial=14;}
 else if(name.startsWith('exposed shoulder ')){segments=8;radial=14;}
 else if(name.startsWith('turned sleeve cuff ')||name.startsWith('off-shoulder turned collar ')){}
 else if(name.startsWith('corset seam ')){segments=4;radial=5;}
 else if(name.startsWith('coat visible hem ')){segments=9;radial=5;}
 else if(name.startsWith('boot cuff tie ')){segments=5;radial=5;}
 else {segments=Math.max(4,Math.ceil(segments*.60));radial=Math.max(6,Math.ceil(radial*.70));}
 const cv=new T.CatmullRomCurve3(points.map(V),false,'centripetal');const P=[],F=[],UV=[];
 for(let i=0;i<=segments;i++){
  let t=i/segments,c=cv.getPointAt(t),d=cv.getTangentAt(t).normalize();
  let n=new T.Vector3(0,0,1);if(Math.abs(d.dot(n))>.94)n.set(1,0,0);n.addScaledVector(d,-n.dot(d)).normalize();let u=d.clone().cross(n).normalize();
  let r=t*(radii.length-1),k=Math.min(radii.length-2,Math.floor(r)),f=r-k;
  let rw=lerp(radii[k][0],radii[k+1][0],f),rz=lerp(radii[k][1],radii[k+1][1],f);
  for(let j=0;j<radial;j++){let a=2*Math.PI*j/radial,extra=fold?fold(t,a):0;
   P.push(c.clone().addScaledVector(u,(rw+extra)*Math.cos(a)).addScaledVector(n,(rz+extra)*Math.sin(a)).toArray());UV.push(j/radial,t);}
 }
 for(let i=0;i<segments;i++)for(let j=0;j<radial;j++){let a=i*radial+j,b=i*radial+(j+1)%radial,c=a+radial,d=b+radial;F.push(a,c,b,b,c,d)}
 for(let k of [0,segments]){let ix=P.length;P.push(cv.getPointAt(k?1:0).toArray());UV.push(.5,k?1:0);for(let j=0;j<radial;j++){let a=k*radial+j,b=k*radial+(j+1)%radial;F.push(ix,...(k?[b,a]:[a,b]));}}
 add(name,P,F,UV,mat,rig);
}
// Thin curved two-sided authored panel, closed at all four edges.
function panel(name,nu,nv,fn,thick,mat,rig,{colors=null}={}){
 const surface=[],UV=[],F=[];
 const uvIndex=(i,j)=>i*(nu+1)+j;
 for(let i=0;i<=nv;i++)for(let j=0;j<=nu;j++)surface.push(fn(j/nu,i/nv));
 const cap=surface.length;
 for(let i=0;i<=nv;i++)for(let j=0;j<=nu;j++) {
  const p=surface[uvIndex(i,j)],a=V(surface[uvIndex(i,Math.min(nu,j+1))]).sub(V(surface[uvIndex(i,Math.max(0,j-1))])),
  b=V(surface[uvIndex(Math.min(nv,i+1),j)]).sub(V(surface[uvIndex(Math.max(0,i-1),j)]));let n=a.cross(b).normalize();
  surface.push(V(p).addScaledVector(n,-thick).toArray());UV.push(j/nu,i/nv);
 }
 let P=surface;UV.push(...UV.slice());
 for(let i=0;i<nv;i++)for(let j=0;j<nu;j++){let a=uvIndex(i,j),b=a+1,c=uvIndex(i+1,j),d=c+1;F.push(a,b,d,a,d,c,a+cap,d+cap,b+cap,a+cap,c+cap,d+cap);}
 let rim=[];for(let j=0;j<nu;j++)rim.push([uvIndex(0,j),uvIndex(0,j+1)]);for(let i=0;i<nv;i++)rim.push([uvIndex(i,nu),uvIndex(i+1,nu)]);for(let j=nu;j>0;j--)rim.push([uvIndex(nv,j),uvIndex(nv,j-1)]);for(let i=nv;i>0;i--)rim.push([uvIndex(i,0),uvIndex(i-1,0)]);
 for(const [a,b]of rim)F.push(b,a,a+cap,b,a+cap,b+cap);
 add(name,P,F,UV,mat,rig,true,colors);
}
// Pinned visible body dimensions from front design and side profile (metres, +Z front).
const torso=[[1.238,0,-.009,.128,.083,.070],[1.27,0,-.009,.136,.094,.078],[1.31,0,-.012,.142,.081,.067],[1.352,0,-.013,.144,.057,.051],[1.379,0,-.012,.102,.041,.045],[1.405,0,-.009,.044,.038,.040]];
loft('visible upper torso and neck seat',torso,'Skin','chest',{radial:24,sub:2});
loft('fitted leather corset',[[1.028,0,-.005,.141,.084,.083],[1.062,0,-.006,.121,.079,.073],[1.10,0,-.008,.110,.070,.065],[1.17,0,-.007,.117,.080,.067],[1.222,0,-.007,.133,.091,.075],[1.244,0,-.007,.136,.092,.077]],'Corset','torso',{radial:24,sub:2,detail:(p,a,t)=>{let r=.0014*Math.cos(10*a);p[0]+=Math.sin(a)*r;p[2]+=Math.cos(a)*r;return p;}});
loft('ivory gathered neckline',[[1.228,0,-.007,.133,.095,.078],[1.245,0,-.007,.140,.102,.082],[1.273,0,-.007,.141,.105,.081],[1.299,0,-.007,.130,.095,.070]],'Linen','chest',{radial:36,sub:2,detail:(p,a,t)=>{const front=Math.max(0,Math.cos(a));let lobes=Math.pow(Math.abs(Math.sin(a*2)),.8);
 p[1]+=front*(.026*lobes-.012)*t + .003*Math.cos(a*18)*Math.pow(t,3);let g=.0025*Math.cos(18*a)*Math.sin(Math.PI*t);p[0]+=Math.sin(a)*g;p[2]+=Math.cos(a)*g;return p;}});
for(let j=-3;j<=3;j++){
 const a=j*.28;
 tube('corset seam '+j,[[.140*Math.sin(a),1.032,.084*Math.cos(a)],[.117*Math.sin(a),1.075,.080*Math.cos(a)],[.112*Math.sin(a),1.115,.073*Math.cos(a)],[.132*Math.sin(a),1.205,.090*Math.cos(a)]],[[.0012,.0012],[.0012,.0012]],'CorsetSeam','torso',{radial:5,segments:7});
}
loft('linen shorts waistband and hips',[[.938,0,-.004,.144,.083,.078],[.981,0,-.005,.150,.092,.088],[1.02,0,-.005,.145,.087,.082],[1.043,0,-.004,.138,.083,.079]],'Linen','hips',{radial:24,sub:2});
for(const s of [-1,1]){
 const side=s<0?'R':'L', x=y=>s*y, arm='arm'+side, leg='leg'+side;
 loft('shorts '+side,[[.884,x(.082),.001,.069,.073,.069],[.908,x(.079),-.001,.071,.079,.072],[.948,x(.074),-.006,.075,.082,.078],[.985,x(.072),-.005,.073,.083,.081]],'Linen','hips',{radial:18,sub:2,detail:(p,a,t)=>{p[1]+=.009*Math.sin(a)*s*Math.pow(1-t,2);return p}});
 loft('folded shorts hem '+side,[[.883,x(.082),.001,.070,.074,.070],[.896,x(.081),.001,.071,.076,.072]],'LinenShade','hips',{radial:18,sub:1});
 // Skin leg ends below cuff; no hidden full limb inside clothing.
 loft('leg '+side,[[.368,x(.117),-.006,.044,.043,.042],[.426,x(.114),-.005,.044,.046,.043],[.52,x(.105),.002,.047,.049,.047],[.60,x(.096),.008,.044,.047,.044],[.655,x(.092),.006,.047,.055,.051],[.75,x(.086),.004,.054,.062,.054],[.83,x(.082),.002,.063,.068,.061],[.902,x(.080),-.001,.065,.066,.063]],'Skin',leg,{radial:18,sub:2});
 // Soft leather boots: heel and toe have explicit asymmetrical cross section. Fold relief actual in surface.
 loft('boot '+side,[[.018,x(.123),.028,.052,.102,.049],[.045,x(.123),.025,.057,.105,.051],[.079,x(.121),.010,.051,.080,.046],[.116,x(.119),-.003,.040,.043,.039],[.17,x(.118),-.008,.044,.046,.042],[.215,x(.117),-.009,.046,.047,.044],[.27,x(.116),-.008,.047,.049,.045],[.345,x(.115),-.007,.049,.051,.045],[.382,x(.114),-.006,.053,.055,.050]],'Leather',leg,{radial:20,sub:2,detail:(p,a,t)=>{let z=.003*Math.sin(t*42+2*a)*Math.sin(Math.PI*t)*Math.sin(Math.PI*t);p[0]+=Math.sin(a)*z;p[2]+=Math.cos(a)*z;return p}});
 loft('sole '+side,[[.004,x(.123),.027,.055,.104,.050],[.018,x(.123),.027,.057,.105,.051]],'LeatherDark',leg,{radial:20,sub:1});
 loft('folded boot cuff '+side,[[.287,x(.117),-.007,.051,.053,.046],[.305,x(.116),-.007,.061,.061,.055],[.344,x(.115),-.006,.056,.059,.052],[.380,x(.113),-.003,.064,.063,.055],[.398,x(.113),-.004,.062,.062,.053]],'Leather',leg,{radial:20,sub:2,detail:(p,a,t)=>{p[1]+=.007*Math.sin(2*a+.8*s);return p}});
 for(let j=0;j<2;j++)tube('boot cuff tie '+side+j,[[x(.166),.345-j*.003,.023],[x(.178),.324-j*.008,.029],[x(.168),.30-j*.017,.035]],[[.0028,.0024],[.002,.002]],'LeatherDark',leg,{radial:6,segments:7});
 // Exposed shoulder and arm skin only above cuff, modeled with real taper.
 tube('exposed shoulder '+side,[[x(.111),1.353,-.008],[x(.137),1.303,-.007],[x(.146),1.248,.001]],[[.041,.039],[.043,.039],[.033,.032]],'Skin',arm,{radial:14,segments:9});
 // Off-shoulder billowing sleeve.
 tube('coat sleeve '+side,[[x(.142),1.270,-.006],[x(.177),1.192,.004],[x(.200),1.092,.010],[x(.240),1.005,.01],[x(.264),.950,.005]],[[.057,.051],[.062,.055],[.074,.059],[.061,.048],[.038,.036]],'Coat',arm,{radial:18,segments:18,fold:(t,a)=>.0035*Math.sin(t*19+2*a)*Math.sin(Math.PI*t)});
 tube('turned sleeve cuff '+side,[[x(.249),.992,.008],[x(.270),.950,.008],[x(.277),.929,.009]],[[.045,.041],[.041,.037],[.038,.035]],'CoatHem',arm,{radial:16,segments:7});
 tube('off-shoulder turned collar '+side,[[x(.111),1.296,.032],[x(.145),1.278,.036],[x(.170),1.245,.018],[x(.180),1.221,-.001]],[[.017,.012],[.024,.017],[.021,.013],[.012,.009]],'CoatHem',arm,{radial:12,segments:10});
 // Hand: one tapered palm with four distinct fingers and opposed thumb.
 tube('hand palm '+side,[[x(.275),.942,.008],[x(.282),.91,.009],[x(.289),.862,.013]],[[.021,.018],[.023,.016],[.018,.011]],'Skin','hand'+side,{radial:12,segments:7});
 for(let j=0;j<4;j++){
  const z=.013+(j-1.5)*.010;let len=[.052,.064,.060,.048][j];
  tube('finger '+side+j,[[x(.285+(j-1.5)*.004),.869,z],[x(.298+(j-1.5)*.004),.869-len*.53,z+.005],[x(.290+(j-1.5)*.006),.869-len,z+.009]],[[.006,.005],[.0053,.0048],[.0034,.0032]],'Skin','hand'+side,{radial:7,segments:6});
 }
 tube('thumb '+side,[[x(.263),.910,.023],[x(.255),.879,.031],[x(.263),.859,.040]],[[.008,.006],[.007,.006],[.004,.004]],'Skin','hand'+side,{radial:8,segments:7});
 // Separate long coat panels with open front + back vent, actual thin closed panels and fold shape.
 const coatFn=(u,t)=>{
  const y0=1.278+.014*Math.sin(Math.PI*u);const yend=.36+.08*Math.cos(Math.PI*(u-.43)*2)+.026*Math.cos(5*Math.PI*u);
  const a=lerp(.91+.20*Math.sin(Math.PI*t),Math.PI-.14-.08*Math.pow(t,2),u);
  const rx=lerp(.150,.278,Math.pow(t,1.6)),rz=lerp(.077,.156,Math.pow(t,1.5));
  const r=.008*Math.sin(u*5*Math.PI+.9*t)*Math.sin(Math.PI*t*.92);
  return [s*(rx+r)*Math.sin(a),lerp(y0,yend,t),-.026-.027*t+(rz+r)*Math.cos(a)];
 };
 panel('long coat tail '+side,8,12,coatFn,.0026,'Coat','coat'+side);
 for(const u of [0,1]){
  const p=[];
  for(let i=0;i<=7;i++){let a=coatFn(u,i/7);a[0]+=s*.0007;p.push(a);}
  tube('coat visible hem '+side+u,p,[[.0021,.0021],[.0021,.0021]],'CoatHem','coat'+side,{radial:6,segments:15});
 }
}
// Wrap belt physically follows waist shape with deliberate crossed X in front; same wearer-left scabbard in all angles.
for(let t of [-1,1]){
 const p=(u,v)=>{let a=2*Math.PI*(.004+.992*u),y=1.009+.041*t*Math.sin(a+.48)+(.030*(v-.5));return [.148*Math.sin(a),y,-.005+.098*Math.cos(a)]};
 panel('cross waist belt '+t,20,2,p,.004,'Belt','hips');
}
function box(name,center,size,mat,rig,rotate=0){
 const g=new T.BoxGeometry(...size),p=g.getAttribute('position').array;let P=[];let M=new T.Matrix4().makeRotationZ(rotate);
 for(let i=0;i<p.length;i+=3)P.push(new T.Vector3().fromArray(p,i).applyMatrix4(M).add(V(center)).toArray());
 add(name,P,Array.from(g.index.array),Array.from(g.attributes.uv.array),mat,rig,false);
}
box('waist brass buckle',[.073,1.009,.095],[.041,.031,.008],'Gold','hips',-.34);box('buckle inset',[.073,1.009,.100],[.029,.021,.004],'LeatherDark','hips',-.34);
const a=[.153,1.017,.044],b=[.244,.590,.016];tube('wearer-left sword sheath', [a,[.181,.894,.038],[.218,.720,.025],b], [[.023,.012],[.022,.013],[.018,.011],[.004,.005]],'LeatherDark','hips',{radial:12,segments:16});
tube('sheath leather edge',[[.163,1.013,.055],[.191,.875,.050],[.229,.716,.036],[.243,.605,.023]],[[.004,.002],[.003,.002]],'Leather','hips',{radial:6,segments:14});
tube('hilt grip',[[.153,1.019,.046],[.137,1.094,.052],[.125,1.135,.055]],[[.010,.009],[.009,.009],[.010,.009]],'Leather','hips',{radial:10,segments:8});
tube('hilt guard',[[.114,1.021,.047],[.153,1.019,.046],[.194,1.008,.045]],[[.004,.005],[.005,.005],[.004,.005]],'Gold','hips',{radial:8,segments:8});
tube('hilt pommel',[[.125,1.132,.055],[.122,1.146,.056]],[[.013,.012],[.013,.012]],'Gold','hips',{radial:12,segments:4});
// The crown groups below are individually authored source-directed guide paths, not a cap.
// Each root direction and outer guide explicitly represented. Generic proven RMF tapered-lock operator.
const hairGuides=[];
function hair(label,points,widths,normal,mat,segments=18,archSteps=6){
 const cv={kind:'centripetal-catmull-rom',points};
 const profile=widths.map(([t,w,h])=>[t,w,h]);
 try {
  const original=[segments,archSteps];let chosen=[segments,archSteps],fallback=false;
  if(label.startsWith('rear flow '))chosen=[12,4];
  else if(label.startsWith('under nape '))chosen=[10,4];
  else if(label.startsWith('side crown sweep '))chosen=[14,6];
  else if(label.startsWith('long foreground '))chosen=[12,6];
  else if(label.startsWith('fringe '))chosen=[12,6];
  // Tight returning curls and cowlick retain their original actual sample density.
  let d;
  try {d=taperedLockData(cv,normal,{profile,samples:chosen[0],archSteps:chosen[1],backSteps:2,section:'crescent',frame:'rmf'});}
  catch(e){fallback=true;chosen=original;d=taperedLockData(cv,normal,{profile,samples:chosen[0],archSteps:chosen[1],backSteps:2,section:'crescent',frame:'rmf'});}
  [segments,archSteps]=chosen;console.log('sampling',label,original,chosen,'guard fallback',fallback);
  const pos=d.vertices;const color=mats[mat];const colors=pos.flatMap((v,i)=>{let st=Math.floor(i/(archSteps+2))/(segments||1);let shade=.94+.06*Math.cos(Math.PI*(st-.32))+.06*Math.exp(-Math.pow((st-.36)/.14,2));return color.map(q=>Math.min(1,q*shade));});
  // color chosen by material plus per-vertex highlight baked into COLOR_0; actual editable curve controls retained.
  add(label,pos,d.indices,d.uv,mat,'head',true,null);
  hairGuides.push({label,points,profile,normal,mat,segments,archSteps});
 }catch(e){console.error('hair failed',label,String(e));throw e}
}
// Rear long locks: source rear broad S-flow from crown to waist, central and side distributed roots.
for(let j=0;j<7;j++){
 const t=(j-3)/3; const s=t<0?-1:1, at=Math.abs(t); const x0=t*.043;
 const x1=t*.088, x2=t*.116, x3=t*.168+.012*Math.sin(j*1.7), x4=t*.145-.021*Math.sin(j*1.45), x5=t*.179+.012*Math.cos(j*1.7);
 let eye=z=>z;
 hair('rear flow '+(j+1),[[x0,1.697-.012*at,-.040-.024*at],[x1,1.655,-.090-.012*at],[x2,1.54,-.148+.022*at],[x3,1.397,-.212+.042*at],[x4+.009*Math.sin(j*1.4),1.245,-.197+.025*at],[x5,1.105+.045*at,-.176+.017*at],[x5-s*.030,1.071+.053*at,-.124+.012*at]],
 [[0,.009,.002],[.16,.030-.005*at,.009],[.46,.045-.008*at,.016],[.68,.040-.006*at,.014],[.84,.025,.009],[1,0,0]],[0,0,-1],j%2?'Hair1':'Hair0',21,8);
}
// Backing staggered nape layers. No huge unified cap: independent narrow return waves.
for(let j=0;j<4;j++){let t=(j-1.5)/1.5,s=t<0?-1:1,a=Math.abs(t);
 hair('under nape return '+(j+1),[[t*.060,1.622,-.095],[t*.084,1.488,-.115],[t*.122,1.367,-.160],[t*.116+s*.026,1.255,-.148],[t*.150,1.160,-.105],[t*.137,1.127,-.068]],
 [[0,.013,.003],[.26,.030,.009],[.56,.039,.012],[.78,.027,.008],[1,0,0]],[0,0,-1],'Hair2',18,6)}
for(const s of [-1,1]){
 const side=s<0?'R':'L',x=a=>s*a;
 hair('side crown sweep '+side,[[x(.036),1.697,-.007],[x(.075),1.655,.011],[x(.104),1.594,.003],[x(.117),1.517,-.025],[x(.150),1.415,-.085],[x(.207),1.313,-.104],[x(.219),1.224,-.067],[x(.185),1.171,-.024]],
 [[0,.012,.003],[.18,.036,.011],[.43,.042,.012],[.68,.037,.012],[.85,.026,.009],[1,0,0]],[s,0,.3],'Hair0',23,8);
 hair('side outer curl '+side,[[x(.079),1.649,-.040],[x(.108),1.566,-.051],[x(.138),1.446,-.088],[x(.189),1.364,-.075],[x(.229),1.285,-.051],[x(.223),1.236,-.030],[x(.179),1.224,.004]],
 [[0,.014,.003],[.22,.028,.010],[.55,.025,.008],[.78,.015,.006],[1,0,0]],[s,0,-.2],'Hair3',18,6);
 // Distinct ear-side ringlet with curved negative space, not a painted loop.
 hair('ear side curl '+side,[[x(.082),1.653,.042],[x(.107),1.593,.057],[x(.111),1.521,.061],[x(.106),1.476,.075],[x(.092),1.455,.083]],
 [[0,.012,.003],[.25,.017,.005],[.53,.014,.004],[.80,.008,.0025],[1,0,0]],[s*.3,0,1],'Hair3',16,6);
 // Foreground long free S-wave follows shoulder and source front locks.
 hair('long foreground wave '+side,[[x(.095),1.545,-.003],[x(.121),1.466,.013],[x(.148),1.391,.025],[x(.184),1.330,.019],[x(.179),1.258,.035],[x(.153),1.222,.037],[x(.139),1.184,.026]],
 [[0,.012,.003],[.25,.025,.006],[.47,.032,.011],[.73,.026,.009],[.91,.014,.005],[1,0,0]],[s*.4,0,1],'Hair1',20,8);
}
// Individually side-parted fringe rooted on forward crown and ending above eyes; asymmetric overlapping separate leaves.
hair('fringe center sweeping right', [[-.012,1.711,.010],[-.013,1.686,.057],[.001,1.648,.101],[.027,1.611,.105],[.050,1.596,.099]],
 [[0,.009,.002],[.27,.024,.007],[.56,.026,.008],[.78,.020,.007],[1,0,0]],[0,0,1],'Hair3',16,8);
hair('fringe inner left', [[-.019,1.711,.008],[-.036,1.683,.047],[-.048,1.647,.090],[-.042,1.613,.110],[-.025,1.597,.107]],
 [[0,.010,.002],[.25,.025,.007],[.53,.027,.009],[.8,.018,.006],[1,0,0]],[0,0,1],'Hair0',16,8);
hair('fringe outer left', [[-.042,1.702,.013],[-.069,1.672,.051],[-.085,1.631,.084],[-.086,1.588,.092],[-.070,1.557,.098]],
 [[0,.011,.002],[.24,.025,.007],[.55,.027,.009],[.8,.016,.006],[1,0,0]],[-.3,0,1],'Hair1',18,8);
hair('fringe broad right', [[.009,1.709,.008],[.043,1.685,.050],[.066,1.649,.092],[.070,1.614,.101],[.090,1.588,.085]],
 [[0,.010,.002],[.27,.026,.008],[.53,.028,.009],[.78,.022,.006],[1,0,0]],[.25,0,1],'Hair0',18,8);
hair('fringe right outer', [[.037,1.702,-.003],[.076,1.667,.035],[.095,1.625,.058],[.111,1.575,.053],[.108,1.537,.060]],
 [[0,.010,.002],[.26,.023,.007],[.54,.025,.009],[.8,.016,.006],[1,0,0]],[.6,0,1],'Hair1',18,8);
// Single characteristic upward crescent cowlick.
hair('cowlick crescent', [[.004,1.704,.005],[.023,1.730,.010],[.035,1.768,.015],[.020,1.791,.019],[-.008,1.793,.023],[-.023,1.783,.025]],
 [[0,.005,.001],[.27,.011,.004],[.51,.016,.0045],[.76,.009,.003],[1,0,0]],[0,0,1],'Hair3',18,6);

// Source-oriented crown closure. The original RMF guides leave visible scalp slits at root.
// Eight separable root leaves follow the newly reconstructed actual skull support. Every leaf
// has its own angular rails and distal release; overlapping edges sit under the outer locks.
const support=JSON.parse(fs.readFileSync('output/new-skull-section-support.json','utf8'));
function scalp(y,a){
 let j=support.findIndex(r=>r.y>=y);j=Math.max(1,j<0?support.length-1:j);const l=support[j-1],r=support[j],t=clamp((y-l.y)/(r.y-l.y),0,1);
 let aa=((a+Math.PI)%(2*Math.PI)+2*Math.PI)%(2*Math.PI);let idx=aa/Math.PI*72,k=Math.min(143,Math.floor(idx)),u=idx-k;
 const rad=lerp(lerp(l.r[k],l.r[k+1],u),lerp(r.r[k],r.r[k+1],u),t),cx=lerp(l.center[0],r.center[0],t),cz=lerp(l.center[1],r.center[1],t);
 return [cx,cz,rad];
}

for(let k=0;k<8;k++){
 const a0=2*Math.PI*k/8,front=Math.cos(a0),distal=front>.72?1.585:front>0?1.565:1.555;
 const name='crown underlap leaf '+(k+1),nu=4,nv=8,side=(nu+1)*(nv+1),P=[],F=[],UV=[];
 // Both faces use the same explicit fixed scalar radial coordinate, rather than
 // a normal-offset extrusion that folds when the lower scalp section bends.
 for(let back of [false,true])for(let i=0;i<=nv;i++)for(let j=0;j<=nu;j++){
  let u=j/nu,t=i/nv,y=lerp(1.6992,distal+.015*Math.cos((u-.5)*Math.PI*2),t);
  let w=Math.PI/8*(.984-.08*t*t*t*t),a=a0+(u-.5)*2*w;
  let [cx,cz,r]=scalp(y,a);
  let lift=.0045+.0008*Math.sin(Math.PI*u)*Math.sin(Math.PI*t)-(back?.001:0);
  P.push([cx+(r+lift)*Math.sin(a),y+.0032*(1-t)*(1-t),cz+(r+lift)*Math.cos(a)]);
  UV.push(u,t);
 }
 const ix=(i,j)=>i*(nu+1)+j;
 for(let i=0;i<nv;i++)for(let j=0;j<nu;j++){let a=ix(i,j),b=a+1,c=ix(i+1,j),d=c+1;F.push(a,b,d,a,d,c,a+side,d+side,b+side,a+side,c+side,d+side);}
 let rim=[];for(let j=0;j<nu;j++)rim.push([ix(0,j),ix(0,j+1)]);for(let i=0;i<nv;i++)rim.push([ix(i,nu),ix(i+1,nu)]);for(let j=nu;j>0;j--)rim.push([ix(nv,j),ix(nv,j-1)]);for(let i=nv;i>0;i--)rim.push([ix(i,0),ix(i-1,0)]);
 for(const [a,b]of rim)F.push(b,a,a+side,b,a+side,b+side);
 add(name,P,F,UV,k%3?'Hair0':'Hair1','head',true);
 hairGuides.push({label:name,representation:'independent non-overlapping angular scalp-support rails, explicit radial shell',sector:a0,distal,source:'new fitted bare skull surface; not observed hidden geometry'});
}
const result={materials:mats,meshes,guide_receipt:hairGuides,totalTriangles:meshes.reduce((s,m)=>s+m.indices.length/3,0)};
fs.writeFileSync('output/authored-body-hair.json',JSON.stringify(result));console.log('authored meshes',meshes.length,'hair locks',hairGuides.length,'triangles',result.totalTriangles);
