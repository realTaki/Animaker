/** Character-specific coiffure from the original visible video, with the
 * rear silhouette inferred from the supplied four-view sheet. Rest metres. */
export type XYZ=[number,number,number];
export type Rails=[XYZ,XYZ][];
export type WillowHairLock={name:string;rails:Rails;normal:XYZ;depth:number;edge:'left'|'right';color:number};
const Y=0xf4e7c7;
const gold=0xf0dfbc;
/** One asymmetrical crown cowlick and five front combed leaf shapes. */
export const fringe:WillowHairLock[]=[
 {name:'Swept center fringe',normal:[.13,.1,1],depth:.013,edge:'right',color:Y,rails:[
 [[-.032,1.725,.019],[.008,1.726,.020]],
 [[-.054,1.695,.093],[.028,1.698,.093]],
 [[-.045,1.656,.125],[.028,1.656,.127]],
 [[-.012,1.625,.128],[.052,1.629,.121]],
 [[.036,1.609,.116],[.038,1.608,.116]]]},
 {name:'Left swept fringe',normal:[-.20,.1,1],depth:.012,edge:'left',color:0xf4e6c5,rails:[
 [[-.047,1.720,.020],[-.018,1.728,.030]],
 [[-.080,1.687,.084],[-.028,1.695,.100]],
 [[-.079,1.647,.110],[-.027,1.650,.133]],
 [[-.074,1.619,.107],[-.041,1.618,.122]],
 [[-.058,1.605,.118],[-.057,1.605,.118]]]},
 {name:'Right swept fringe',normal:[.30,.1,1],depth:.013,edge:'right',color:0xf4e6c5,rails:[
 [[.005,1.727,.028],[.041,1.720,.021]],
 [[.025,1.700,.095],[.077,1.682,.079]],
 [[.037,1.656,.121],[.091,1.645,.092]],
 [[.057,1.628,.119],[.092,1.619,.089]],
 [[.078,1.606,.099],[.080,1.606,.098]]]},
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
 {name:'Spring cowlick',normal:[.15,0,1],depth:.012,edge:'left',color:0xf6e7c7,rails:[
 [[-.006,1.720,.006],[.021,1.721,.006]],
 [[-.013,1.763,.007],[.017,1.761,.011]],
 [[-.004,1.796,.021],[.024,1.786,.024]],
 [[.027,1.807,.035],[.052,1.793,.034]],
 [[.061,1.792,.044],[.061,1.790,.044]]]}
];
/** Full broad back curtain; each long clump has two physical guide edges.
 * Vary asymmetric curl heights and widths rather than mirror identical ends. */
export const longLocks:WillowHairLock[]=[];
for(const s of [-1,1]){
 const k=(a:XYZ)=>[s*a[0],a[1]+(s>0?.004:0),a[2]] as XYZ;
 const arm:Rails=[
 [[.072,1.659,.028],[.103,1.634,.020]],
 [[.092,1.570,.021],[.138,1.560,-.047]],
 [[.096,1.472,.038],[.142,1.470,-.047]],
 [[.110,1.375,.042],[.169,1.353,-.026]],
 [[.140,1.280,.065],[.194,1.272,.011]],
 [[.179,1.191,.072],[.214,1.188,.031]],
 [[.191,1.123,.062],[.226,1.130,.026]],
 [[.217,1.084,.051],[.245,1.104,.033]],
 [[.242,1.120,.043],[.257,1.123,.044]],
 [[.254,1.150,.038],[.255,1.152,.038]]];
 const front:Rails=[
 [[.054,1.657,.086],[.099,1.644,.044]],
 [[.092,1.567,.065],[.129,1.557,.015]],
 [[.108,1.460,.053],[.148,1.451,.005]],
 [[.151,1.368,.063],[.196,1.357,.019]],
 [[.175,1.272,.074],[.215,1.269,.036]],
 [[.176,1.172,.079],[.216,1.168,.047]],
 [[.146,1.120,.094],[.185,1.104,.063]],
 [[.133,1.132,.100],[.135,1.133,.100]]];
 longLocks.push({name:'Long side curl '+s,rails:arm.map(r=>r.map(k) as [XYZ,XYZ]),normal:[s*.65,0,-.28],depth:.029,edge:s>0?'right':'left',color:gold});
 longLocks.push({name:'Front cheek lock '+s,rails:front.map(r=>r.map(k) as [XYZ,XYZ]),normal:[s*.3,0,.95],depth:.020,edge:s>0?'left':'right',color:Y});
}
// Separate outer ribbons are swept around the scalp and undulate at
// staggered heights; the continuous inner curtain provides coherent volume.
for(let i=0;i<6;i++){
 const q=(i-2.5)/2.5,w=.035+(.012*(1-Math.abs(q))),base=q*.110,offset=.020*Math.sin(i*1.68);
 const row=(y:number,c:number,z:number,width:number):[XYZ,XYZ]=>[[c-width,y,z],[c+width,y+.006*Math.sin(i),z+.006*Math.cos(i)]];
 const curl=Math.sign(q)||1,tip=1.090+.047*Math.sin(i*1.73);
 const rails:Rails=[
 row(1.688,base*.61,-.089,w*.52),row(1.613,base,-.148,w*.94),row(1.523,base*1.06,-.147,w),
 row(1.430,base*1.28+offset*.6,-.136,w*.99),row(1.330,base*1.39-offset*.8,-.160,w*.85),
 row(1.232,base*1.49+offset,-.174,w*.78),row(tip+.065,base*1.48+offset*.9,-.17,w*.75),
 row(tip,base*1.60+offset*.6+curl*.021,-.151,w*.50),
 row(tip+.008,base*1.66+offset*.5+curl*.040,-.142,w*.26),
 row(tip+.034,base*1.65+offset*.5+curl*.047,-.135,.0005)];
 longLocks.push({name:'Back curling curtain '+i,rails,normal:[q*.38,0,-1],depth:.020,edge:i%2?'right':'left',color:i%2?0xf2e2bf:Y});
}
