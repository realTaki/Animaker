/** Character-specific coiffure from the original visible video, with the
 * rear silhouette inferred from the supplied four-view sheet. Rest metres. */
export type XYZ=[number,number,number];
export type Rails=[XYZ,XYZ][];
export type WillowHairLock={name:string;rails:Rails;normal:XYZ;depth:number;edge:'left'|'right';color:number};
const Y=0xf4e7c7;
const gold=0xf0dfbc;
/** One asymmetrical crown cowlick and five front combed leaf shapes. */
export const fringe:WillowHairLock[]=[
 {name:'Swept center fringe',normal:[.13,.1,1],depth:.0095,edge:'right',color:Y,rails:[
 [[-.032,1.725,.019],[.008,1.726,.020]],
 [[-.054,1.695,.093],[.028,1.698,.093]],
 [[-.034,1.656,.125],[.028,1.656,.127]],
 [[-.018,1.620,.136],[.043,1.618,.132]],
 [[.021,1.582,.125],[.0214,1.582,.125]]]},
 {name:'Left swept fringe',normal:[-.20,.1,1],depth:.012,edge:'left',color:0xf4e6c5,rails:[
 [[-.047,1.720,.020],[-.018,1.728,.030]],
 [[-.080,1.687,.084],[-.044,1.695,.100]],
 [[-.079,1.647,.110],[-.048,1.650,.133]],
 [[-.074,1.618,.111],[-.048,1.613,.133]],
 [[-.061,1.586,.120],[-.0606,1.586,.120]]]},
 {name:'Right swept fringe',normal:[.30,.1,1],depth:.013,edge:'right',color:0xf4e6c5,rails:[
 [[.005,1.727,.028],[.041,1.720,.021]],
 [[.025,1.700,.095],[.077,1.682,.079]],
 [[.037,1.656,.121],[.091,1.645,.092]],
 [[.044,1.616,.130],[.090,1.613,.097]],
 [[.066,1.587,.113],[.0664,1.587,.113]]]},
 {name:'Left temple rim',normal:[-.65,.06,.75],depth:.015,edge:'left',color:0xf2e2bf,rails:[
 [[-.062,1.712,.011],[-.041,1.722,.029]],
 [[-.101,1.683,.071],[-.076,1.691,.090]],
 [[-.111,1.628,.063],[-.079,1.633,.101]],
 [[-.116,1.583,.048],[-.095,1.582,.073]],
 [[-.112,1.559,.054],[-.111,1.557,.054]]]},
 {name:'Right temple rim',normal:[.65,.06,.75],depth:.014,edge:'right',color:0xf2e2bf,rails:[
 [[.035,1.723,.026],[.061,1.713,.011]],
 [[.072,1.694,.091],[.105,1.678,.063]],
 [[.083,1.641,.096],[.111,1.626,.057]],
 [[.095,1.587,.075],[.117,1.583,.037]],
 [[.108,1.562,.044],[.109,1.561,.044]]]},
 {name:'Spring cowlick',normal:[.15,0,1],depth:.011,edge:'left',color:0xf6e7c7,rails:[
 [[-.006,1.722,.006],[.022,1.724,.012]],
 [[-.015,1.765,.009],[.014,1.763,.016]],
 [[-.012,1.798,.021],[.022,1.792,.029]],
 [[.017,1.828,.032],[.026,1.803,.043]],
 [[.047,1.827,.042],[.052,1.810,.046]],
 [[.074,1.797,.053],[.0744,1.797,.053]]]}
];
// Individually shorter fringe between larger leading crescents. The roots
// are tucked below the broad cap; tips do not sweep across both eyes.
fringe.push({name:'Central narrow fringe',normal:[.03,.05,1],depth:.007,edge:'right',color:0xf5e7c7,rails:[
 [[-.006,1.721,.046],[.011,1.725,.046]],
 [[-.027,1.687,.112],[-.005,1.690,.114]],
 [[-.032,1.643,.150],[-.008,1.645,.149]],
 [[-.029,1.610,.151],[-.014,1.605,.149]],
 [[-.024,1.580,.133],[-.0235,1.580,.133]]
]});
/** Full broad back curtain; each long clump has two physical guide edges.
 * Vary asymmetric curl heights and widths rather than mirror identical ends. */
export const longLocks:WillowHairLock[]=[];
for(const s of [-1,1]){
 const k=(a:XYZ)=>[s*a[0],a[1]+(s>0?.004:0),a[2]] as XYZ;
 const arm:Rails=[
 [[.072,1.659,.028],[.103,1.634,.020]],
 [[.092,1.578,-.010],[.120,1.561,-.085]],
 [[.102,1.472,.015],[.141,1.470,-.047]],
 [[.098,1.375,.025],[.155,1.359,-.043]],
 [[.139,1.280,.057],[.194,1.272,-.003]],
 [[.157,1.188,.076],[.200,1.181,.025]],
 [[.183,1.123,.059],[.223,1.130,.021]],
 [[.217,1.084,.051],[.245,1.104,.033]],
 [[.242,1.120,.043],[.257,1.123,.044]],
 [[.254,1.150,.038],[.255,1.152,.038]]];
 const front:Rails=[
 [[.054,1.657,.086],[.099,1.644,.044]],
 // The supplied four-view design has a short curled temple/ear lock,
 // not a long antenna projecting in front of the upper bodice.
 [[.088,1.586,.071],[.115,1.576,.036]],
 [[.100,1.545,.056],[.124,1.539,.010]],
 [[.105,1.512,.048],[.133,1.506,.015]],
 [[.111,1.481,.038],[.125,1.478,.020]],
 [[.104,1.462,.028],[.113,1.459,.018]],
 [[.100,1.459,.025],[.1004,1.459,.025]]];
 longLocks.push({name:'Long side curl '+s,rails:arm.map(r=>r.map(k) as [XYZ,XYZ]),normal:[s*.65,0,-.28],depth:.018,edge:s>0?'right':'left',color:gold});
 longLocks.push({name:'Front cheek lock '+s,rails:front.map(r=>r.map(k) as [XYZ,XYZ]),normal:[s*.35,0,.92],depth:.0135,edge:s>0?'left':'right',color:Y});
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
 else if(lock.name.startsWith('Front cheek lock')&&y>1.46)shift=.012*(1-ease(1.61,1.655,y));
 else if(lock.name.startsWith('Front cheek lock'))shift=.055*collar;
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
