/** Character-specific coiffure from the original visible video, with the
 * rear silhouette inferred from the supplied four-view sheet. Rest metres. */
export type XYZ=[number,number,number];
export type Rails=[XYZ,XYZ][];
export type WillowHairLock={name:string;rails:Rails;normal:XYZ;depth:number;edge:'left'|'right';color:number};
const Y=0xf4e7c7;
const gold=0xf0dfbc;
/** One attached, physically curved crescent cowlick. */
export const cowlick:WillowHairLock={name:'Spring cowlick',normal:[.12,0,1],depth:.0054,edge:'left',color:0xf6e7c7,rails:(()=>{
  // True crescent stations with sections perpendicular to the local path.
  // A small attached base and smooth radius avoid a blocky hook.
  const c:XYZ[]=[[.008,1.724,.009],[-.002,1.741,.015],[-.009,1.759,.021],[-.002,1.776,.027],[.014,1.782,.033],[.028,1.776,.038],[.035,1.760,.043]];
  const w=[.0048,.0068,.0082,.0076,.0052,.0032,.0003];
  return c.map((p,i)=>{const a=c[Math.max(0,i-1)],b=c[Math.min(c.length-1,i+1)],dx=b[0]-a[0],dy=b[1]-a[1],d=Math.hypot(dx,dy);const u=dy/d*w[i],v=-dx/d*w[i];return [[p[0]-u,p[1]-v,p[2]],[p[0]+u,p[1]+v,p[2]]] as [XYZ,XYZ]});
 })()};
/** Full broad back curtain; each long clump has two physical guide edges.
 * Vary asymmetric curl heights and widths rather than mirror identical ends. */
export const longLocks:WillowHairLock[]=[];
for(const s of [-1,1]){
 const k=(a:XYZ)=>[s*a[0],a[1]+(s>0?.004:0),a[2]] as XYZ;
 const arm:Rails=[
 [[.066,1.659,.007],[.094,1.638,-.012]],
 [[.082,1.578,-.065],[.107,1.570,-.114]],
 [[.092,1.472,-.014],[.134,1.470,-.066]],
 [[.098,1.375,.025],[.155,1.359,-.043]],
 [[.139,1.280,.057],[.194,1.272,-.003]],
 [[.157,1.188,.076],[.200,1.181,.025]],
 [[.183,1.123,.059],[.223,1.130,.021]],
 [[.217,1.084,.051],[.245,1.104,.033]],
 [[.242,1.120,.043],[.257,1.123,.044]],
 [[.254,1.150,.038],[.255,1.152,.038]]];
 const front:Rails=[
 [[.061,1.663,.040],[.091,1.649,.014]],
 // Original adult swordswoman has a visible auricle framed by the
 // crescent upper fringe; this short lock descends *behind* the ear and
 // curves up by the neck. It is not a rectangular flap over the eye.
 [[.080,1.608,.008],[.105,1.601,-.032]],
 [[.095,1.566,-.046],[.119,1.558,-.074]],
 [[.100,1.532,-.052],[.120,1.525,-.081]],
 [[.102,1.495,-.038],[.122,1.491,-.063]],
 [[.111,1.480,-.023],[.126,1.478,-.043]],
 [[.126,1.501,-.015],[.1264,1.501,-.015]]];
 longLocks.push({name:'Long side curl '+s,rails:arm.map(r=>r.map(k) as [XYZ,XYZ]),normal:[s*.65,0,-.28],depth:.018,edge:s>0?'right':'left',color:gold});
 // The near-side short ear curl is now one physical body with its own
 // rig, instead of stacking a second free strip over this cheek lock.
 if(s<0)longLocks.push({name:'Front cheek lock '+s,rails:front.map(r=>r.map(k) as [XYZ,XYZ]),normal:[s*.66,.06,.74],depth:.0065,edge:'right',color:Y});
 // Source frames 0.10 and 1.20s show substantially different visible
 // volumes: the far shoulder supports a broad long curved blond clump,
 // while the near auricle has a short curl and the largest hair mass is
 // behind the shoulder. Give each a fixed role-specific rest guide,
 // not an angle-dependent choice. The inferred back reference stays
 // secondary; posed film motion does not determine hidden-side geometry.
 const drape:Rails=s<0?[
 [[.055,1.665,.066],[.084,1.652,.043]],
 [[.073,1.615,.061],[.108,1.608,.016]],
 [[.086,1.549,.055],[.139,1.541,.012]],
 [[.093,1.478,.043],[.151,1.468,.052]],
 [[.101,1.403,.061],[.159,1.397,.088]],
 [[.106,1.329,.127],[.151,1.325,.151]],
 [[.106,1.257,.145],[.148,1.250,.167]],
 [[.119,1.186,.134],[.163,1.183,.151]],
 [[.143,1.127,.126],[.181,1.136,.145]],
 [[.159,1.109,.131],[.198,1.129,.142]],
 [[.182,1.129,.135],[.210,1.148,.140]],
 [[.199,1.152,.137],[.213,1.159,.139]],
 [[.209,1.174,.138],[.2094,1.174,.138]]]:[
 // A genuinely shorter side curl passes beside (not over) the ear,
 // around the collarbone and back up. This preserves the exposed ear
 // and separates the short, near shoulder volume from the long rear.
 [[.064,1.664,.044],[.079,1.654,.020]],
 [[.077,1.615,.010],[.097,1.610,-.024]],
 [[.105,1.558,-.032],[.127,1.551,-.059]],
 [[.116,1.520,-.032],[.140,1.514,-.064]],
 [[.121,1.484,-.016],[.145,1.479,-.044]],
 [[.125,1.464,.004],[.146,1.458,-.020]],
 [[.142,1.451,.016],[.157,1.456,-.003]],
 [[.156,1.464,.020],[.169,1.475,.007]],
 [[.167,1.488,.010],[.1674,1.488,.010]]];

 longLocks.push({name:'Front drape lock '+s,rails:drape.map(r=>r.map(k) as [XYZ,XYZ]),normal:s<0?[s*.32,.10,1]:[.62,.09,.78],depth:s<0?.019:.007,edge:s>0?'right':'left',color:s>0?0xf3e5c2:0xf4e7c7});

}
/** Short inner layer provides continuous body and staggered visible slivers,
 * while outer ribbons have deliberately wider, longer curled ends. */
export const innerLocks:WillowHairLock[]=[];
for(let i=0;i<5;i++){
 const q=(i-2)/2,w=.020+(1-Math.abs(q))*.009,base=q*(i===0||i===4?.080:.093),phase=i*1.6;
 const row=(y:number,c:number,z:number,wide:number):[XYZ,XYZ]=>[[c-wide,y,z],[c+wide,y+.004*Math.sin(i),z+.005*Math.cos(i)]];
 const end=1.185+.027*Math.sin(phase);
 innerLocks.push({name:'Inner layered lock '+i,normal:[q*.35,0,-1],depth:i===2?.018:.0115,color:0xeddbb6,edge:i%2?'right':'left',rails:[
 row(1.675,base*.51,-.083,w*.48),row(1.605,base*.94,-.130,w*.88),row(1.511,base*1.09,-.135,w),
 row(1.410,base*1.19+.013*Math.sin(phase),-.128,w*.93),row(1.320,base*1.33-.018*Math.sin(phase),-.143,w*.82),
 row(end+.030,base*1.43+.010*Math.cos(phase),-.152,w*.50),row(end,base*1.48,-.155,.0007)]});
}
for(let i=0;i<7;i++){
 const q=(i-3)/3,w=.028+(.016*(1-Math.abs(q))),base=q*.115,phase=i*1.93;
 const row=(y:number,c:number,z:number,width:number):[XYZ,XYZ]=>[[c-width,y+.003*Math.sin(i),z-.005*Math.cos(i)],[c+width,y+.004*Math.cos(i),z+.005*Math.cos(i)]];
 const curl=Math.sign(q)||1,tip=1.085+.039*Math.sin(i*1.80);
 const rails:Rails=[
 row(1.690,base*.48,-.085,w*.47),row(1.617,base*.90,-.144,w*.84),row(1.528,base*1.11,-.157,w),
 row(1.425,base*1.30+.019*Math.sin(phase),-.147-.014*Math.cos(phase),w*.96),
 row(1.328,base*1.38-.019*Math.sin(phase),-.174+.010*Math.cos(phase),w*.91),
 row(1.237,base*1.42+.021*Math.sin(phase),-.171-.015*Math.sin(phase),w*.78),
 row(tip+.075,base*1.43-.021*Math.sin(phase),-.185,w*.70),
 row(tip+.025,base*1.55+curl*.022,-.169,w*.53),row(tip,base*1.65+curl*.047,-.151,w*.35),
 row(tip+.028,base*1.67+curl*.070,-.142,.0006)];
 longLocks.push({name:'Back curling curtain '+i,rails,normal:[q*.46,0,-1],depth:.014,edge:i%2?'right':'left',color:i%2?0xf0dfba:Y});
}

// The free part travels behind the shoulder and coat, rather than inside their
// fabric. These are role-specific guide landmarks in the physical body frame.
// Pin upper comb roots; let the lower front lock sweep over the front of the
// sleeve and the side lock fall behind it.
const clamp=(x:number)=>Math.max(0,Math.min(1,x));
const ease=(a:number,b:number,y:number)=>{const t=clamp((y-a)/(b-a));return t*t*(3-2*t)};
for(const lock of [...longLocks,...innerLocks])for(const row of lock.rails){
 const y=(row[0][1]+row[1][1])*.5;
 const free=1-ease(1.375,1.575,y),collar=1-ease(1.31,1.49,y),layer=1-ease(1.47,1.67,y);
 let shift=0;
 if(lock.name.startsWith('Long side curl'))shift=-.155*free-.065*collar;
 // Separate the cheek curtain from the upper skull a little above its visible
 // descent. The very top root still sits under the temple cap.
 else if(lock.name.startsWith('Front cheek lock')&&y>1.46)shift=0;
 else if(lock.name.startsWith('Front cheek lock'))shift=0;
 else if(lock.name.startsWith('Front drape lock'))shift=0;
 else if(lock.name.startsWith('Inner layered lock')){
  const i=Number(lock.name.at(-1));shift=-.043*free-(i%2?.012:0)*layer;
  // Keep one continuous inner spine physically behind the crown. This is
  // the narrow side-view hole measured at y1.46–1.62, z=-.164..-.198 m.
  if(i===2)shift-=.008*layer*(1-ease(1.57,1.66,y));
 }else{
  const i=Number(lock.name.at(-1));shift=-.055*free-(i%2?.035:.004)*layer;
 }

 for(const q of row)q[2]+=shift;
}

/** R16: preserve the rounded, tapered upper skull in the 0.10 s/7.0 s
 * film frames, but retain flowing irregular ends down to the sash. The
 * supplied rear design is used only to infer hidden clump ordering.
 * These are role-guide coordinates, not a per-camera mesh deformation. */
for(const lock of [...longLocks,...innerLocks]){
 const rear=/Back curling|Inner layered/.test(lock.name),side=lock.name.startsWith('Long side curl');
 if(!rear&&!side)continue;
 const i=Number(lock.name.split(' ').at(-1)),central=rear?(1-Math.min(1,Math.abs(i-(lock.name.startsWith('Inner')?2:3))/(lock.name.startsWith('Inner')?2:3))):0;
 for(const row of lock.rails){
  const y=(row[0][1]+row[1][1])*.5,upper=ease(1.48,1.565,y)*(1-ease(1.64,1.70,y)),free=1-ease(1.20,1.48,y);
  const lower=1-ease(1.18,1.48,y);
  for(const p of row){
   p[0]*=1-(side?.12:.085)*upper+.095*lower;
   p[1]-=(side?.043:.049+.043*central)*free;
   p[2]-=.031*free;
  }
 }
}

/** Shared one-to-one role-space groom map. The first triangular
 * coordinate map lifts the lower hair consistently at fixed x,z; the
 * second narrows the near-side positive x at fixed adjusted y,z.
 * With fixed x,z the y derivative stays >=1-.032*1.5/.17 >0.
 * With fixed y,z and .26 max strength the x derivative remains positive:
 * x*ease' on [0,0.03] <= 1.5; 1-.26*(1+1.5)>0.
 * The z coordinate stays physically BEHIND the garment instead of radial
 * shrinkage pushing the animated long return forward into the sleeve.
 * Same map on all layers/strokes, independent of camera and pose.
 */
export function fitNearRearGroom(x:number,y:number,z:number):XYZ{
 const nx=ease(0,.03,x),rear=ease(.08,.13,-z);if(nx*rear===0)return [x,y,z];
 const raised=y+.032*nx*rear*(1-ease(1.07,1.24,y));
 const middle=ease(1.18,1.32,raised)*(1-ease(1.43,1.55,raised));
 const tail=1-ease(1.07,1.24,raised);
 const scale=1-.26*nx*rear*(middle+tail-middle*tail);
 return [x*scale,raised,z];
}

/** Irregular front-lobe angular controls, measured in the primary observed
 * frontal 11.0s and oblique .10/1.20s film frames. The hairline tips descend
 * slightly farther over the forehead, separated by curved tapering grooves.
 * Each ink guide follows the same connected 3D crown parameterization. */
export const willowFringe={
  // R43: inverse regularized controls from the observed 11.0s front,
  // with the original positive/negative temporal attachment retained.
  // These are actual role-independent-camera angular coordinates.
  tipDepth:[[-1.42,0],[-1.13,.018],[-.94,-.03],[-.80,-.075],[-.71,-.10],[-.64,-.136],[-.57,-.19],[-.51,-.272],[-.462,-.384],[-.40,-.495],[-.355,-.235],[-.316,-.123],[-.256,-.034],[-.197,.031],[-.125,.080],[-.06,.020],[.00,.037],[.13,.069],[.21,.030],[.26,.040],[.35,-.003],[.43,.006],[.50,.003],[.58,-.050],[.64,-.046],[.71,-.070],[.80,-.077],[.94,.025],[1.16,-.018],[1.42,0]],
  strokes:[
   {a:-1.21,b:-.91,start:.30,end:.95,curve:-.13,width:.0047},
   {a:-.81,b:-.47,start:.16,end:.99,curve:-.19,width:.0060},
   {a:-.37,b:-.58,start:.16,end:.56,curve:-.12,width:.0042},
   {a:-.14,b:-.11,start:.22,end:.99,curve:-.15,width:.0061},
   {a:.05,b:.23,start:.26,end:.96,curve:-.13,width:.0055},
   {a:.23,b:.49,start:.20,end:.97,curve:.08,width:.0055},
   {a:.55,b:.73,start:.36,end:.99,curve:.04,width:.0048},
   {a:.92,b:1.10,start:.45,end:.87,curve:-.06,width:.0041}
  ],
  glints:[
   {a:-.55,b:-.52,start:.31,end:.43,curve:-.045,width:.0080},
   {a:-.13,b:-.11,start:.37,end:.49,curve:.030,width:.0075},
   {a:.19,b:.27,start:.32,end:.43,curve:.029,width:.0070},
   {a:.42,b:.46,start:.33,end:.39,curve:.020,width:.0045}
  ]
} as const;

/** Taper only the actual scalp attachment sections which the R39c object-ID
 * turntable identifies as projecting near the crown. The fixed free body
 * beyond the first 16% (rear pairs) or 25% (side lock) is untouched.
 * Radius and small center recession are continuous, in the existing
 * section frame, not a new guide fit or a camera correction. */
export function willowRootInlay(name:string,t:number):{radius:number,recess:number}{
 if(name==='Back curling curtain 0'||name==='Back curling curtain 6'){
  const w=1-ease(.00,.16,t);
  return {radius:1-.58*w,recess:.13*w};
 }
 if(name==='Long side curl 1'){
  const w=1-ease(.08,.25,t);
  return {radius:1-.42*w,recess:.075*w};
 }
 return {radius:1,recess:0};
}

/** R45 observed left ear exposure: same longitudinal station on the real
 * swept body and its ink. Keep the crown attachment and long tip unchanged;
 * the upper drape curves out and back around the auricle, then joins the
 * original long shoulder lock. Coordinates are rest-space metres. */
export function willowLeftEarTuck(t:number):{radius:number,dx:number,dz:number}{
 const wx=ease(.028,.125,t)*(1-ease(.270,.43,t));
 const wz=ease(.105,.170,t)*(1-ease(.225,.310,t));
 return {radius:1-.20*wx,dx:-.038*wx,dz:-.048*wz};
}
