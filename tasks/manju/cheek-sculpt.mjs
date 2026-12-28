// Role-specific symmetric shape field, selected solely on the actual fit
// contours of the accepted source camera rows490..550. Strongest support
// is the side-cheek / physical pinna connection, NOT the central chin.
const sat=x=>Math.max(0,Math.min(1,x)),s=x=>{x=sat(x);return x*x*(3-2*x)};
export function lateralCheekPoint(p,amp=.032){
 const [x,y,z]=p;
 let d=amp*s((y-.12)/.09)*s((.42-y)/.11)*s((z+.14)/.09)*s((.21-z)/.13)*s((Math.abs(x)-.20)/.13)*(1-s((z-.06)/.10)*s((y-.24)/.08));
 // The actual previous head's 1024 eye-ring positions in all nine sampled
 // poses stay below .0005H in this field; a smooth zero zone keeps them
 // bit-identical. Actual physical eye meshes are separately protected.
 d*=s((d-.0005)/.00075);
 return d===0?p.slice():[x-Math.sign(x)*d,y,z]
}
