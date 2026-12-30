/* Offline surface model. Positions in units of face half-width at eye height.
 * +x image right, +y up, +z anterior. Independent analytic eye patches.
 * Requires a compact aggregate spline, and eye-relative preset geometry. */
function SurfaceLab(prior) {
 'use strict'
 const PI=Math.PI,TAU=2*PI,rad=PI/180,{sin,cos,tan,sqrt,pow,abs,exp,min,max,atan2,hypot}=Math
 const clamp=(v,a,b)=>min(b,max(a,v)), lerp=(a,b,t)=>a+(b-a)*t
 const mix=(a,b,t)=>[lerp(a[0],b[0],t),lerp(a[1],b[1],t),lerp(a[2],b[2],t)]
 const smooth=(a,b,v)=>{let t=clamp((v-a)/(b-a),0,1);return t*t*(3-2*t)}
 const gauss=(v,s)=>exp(-.5*(v/s)**2)
 const base={height:1.05,jaw:5,cheek:0,cheekY:.395,temple:1,noseAt:.28,nose:.231,bridge:1,
  mouthAt:.635,mouth:.252,smile:.027,lip:.007,eyeX:.545,eyeW:.507,eyeH:.33,slant:.045,
  corner:.041,blink:0,arch:.05,sharpen:.20,browY:.368,browTilt:.008,browArch:.059,lash:.037,
  socket:.091,orbitZ:0,lidAngle:10.46,irisW:.374,aspect:1.273,irisDX:-.028,irisDY:.033,
  yawI:13.55,leanI:10.9,bowl:.025,ratio:1.25,inset:.079,basin:.153,pupil:.37,turn:0,
  taper:.319,chinEase:0,orbitTurn:0,arcMix:0,arcSoft:.335,wingW:1,wingY:.045,inkOuter:1,wingSplit:.18}
 const bounds={height:[.71,1.40],jaw:[2.85,7.5],cheek:[-.051,.058],cheekY:[.325,.488],temple:[.87,1.13],
  noseAt:[.16,.405],nose:[.115,.30],bridge:[.62,1.54],mouthAt:[.50,.76],mouth:[.125,.54],smile:[-.035,.084],lip:[0,.025],
  eyeX:[.397,.655],eyeW:[.23,.752],eyeH:[.074,.548],slant:[-.275,.275],corner:[-.12,.128],blink:[0,.98],arch:[-.33,.33],
  sharpen:[0,.62],browY:[.246,.725],browTilt:[-.19,.275],browArch:[.002,.117],lash:[.009,.085],
  socket:[.045,.14],orbitZ:[-.078,.078],lidAngle:[0,20],irisW:[.135,.523],aspect:[.84,1.59],irisDX:[-.115,.073],
  irisDY:[-.066,.111],yawI:[0,24],leanI:[-3,20],bowl:[0,.054],ratio:[.60,1.85],
  inset:[.041,.137],basin:[.065,.28],pupil:[.14,.58],turn:[-.044,.058],
  taper:[.084,.48],chinEase:[-.035,.046],orbitTurn:[-.056,.073],arcMix:[0,1],arcSoft:[0,1],wingW:[.23,1.67],wingY:[-.092,.158],inkOuter:[.32,1.95],wingSplit:[0,1]}
 // Each contour runs from the inner to the outer canthus. Separate breakpoints
 // on the two lids let a low outer corner coexist with a nearly level upper arch.
 const arcKeys=[]
 for(const side of ['up','lo']){
  for(const [k,arr] of Object.entries({X:[.25,.75],H:[.433,.433],T:[.12,.50,.88],B:[.344,.565,.344]})){
   arr.forEach((v,i)=>{
    const name=side+k+(i+1)
    arcKeys.push(name);base[name]=v
    bounds[name]=k==='X'?(i===0?[.065,.477]:[.523,.935]):k==='T'?[.012,.988]:[.007,1.20]
   })
  }
 }
 // Additional portrait controls are optional. Legacy presets keep their
 // original serialized parameters, object ordering, and closed lip line.
 const details={lipOffset:0,upperRoll:.009,lowerRoll:.012,lowerShow:.105,tongueLift:.18,mouthGap:0,toothShow:.20,browBulk:0,browSpan:.42,browOffset:0,lashWrap:0,lashFan:0,foldGap:.048,cheekSoft:0,profileArc:0,noseSharp:0,foreSet:0,browSet:0,bridgeBend:0,noseBed:0,midSet:0,lipSet:0,chinSet:0,jawSet:0,malarSet:0,socketSet:0,jawArc:0,faceArc:0,templeSet:0,jawRoll:0,chinRound:0,nostrilShade:0,pupilWidth:1,pupilTaper:0}
 const detailBounds={lipOffset:[-.016,.016],upperRoll:[0,.024],lowerRoll:[0,.028],lowerShow:[0,.24],tongueLift:[0,.33],mouthGap:[0,.57],toothShow:[0,.46],browBulk:[0,.235],browSpan:[.14,.83],browOffset:[-.17,.17],lashWrap:[0,.16],lashFan:[0,1],foldGap:[.006,.11],cheekSoft:[0,1],profileArc:[0,1],noseSharp:[0,1],foreSet:[-0.1,0.1],browSet:[-0.075,0.075],bridgeBend:[-0.034,0.034],noseBed:[-0.088,0.088],midSet:[-0.095,0.095],lipSet:[-0.115,0.115],chinSet:[-0.125,0.125],jawSet:[-0.14,0.14],malarSet:[-0.112,0.112],socketSet:[-0.076,0.076],jawArc:[-0.022,0.022],faceArc:[-0.029,0.029],templeSet:[-.075,.075],jawRoll:[-.073,.073],chinRound:[0,1],nostrilShade:[0,1],pupilWidth:[.16,1.3],pupilTaper:[0,1]}
 function lidParts(p,side){
  const x=[0,p[side+'X1'],p[side+'X2'],1],y=[0,p[side+'H1'],p[side+'H2'],0]
  return [0,1,2].map(i=>[[x[i],y[i]],[lerp(x[i],x[i+1],p[side+'T'+(i+1)]),p[side+'B'+(i+1)]],[x[i+1],y[i+1]]])
 }
 function lidY(seg,x){
  const [[x0,y0],[a,b],[x1,y1]]=x<seg[0][2][0]?seg[0]:x<seg[1][2][0]?seg[1]:seg[2]
  const b1=a-x0,d=x-x0,t=clamp(d/(b1+sqrt(max(0,b1*b1+(x1-x0-2*b1)*d))),0,1)
  return y0*(1-t)**2+2*b*t*(1-t)+y1*t*t
 }
 // Smooth over a small angular neighborhood. The canthi are fixed and the
 // upper and lower residuals stay positive, even when the six arcs differ.
 function lids(p){
  const {eyeW,eyeH,eyeX,arcMix,arch,sharpen}=p
  const n=252,raw=[]
  let ext=null
  if(arcMix>0){
   const step=max(.48,.45+6.1*p.arcSoft),radius=Math.ceil(3.3*step)
   const weights=Array.from({length:radius*2+1},(_,j)=>Math.exp(-.5*((j-radius)/step)**2))
   for(const side of ['up','lo']){
    const seg=lidParts(p,side)
    const h=Array.from({length:n+1},(_,i)=>lidY(seg,(1-cos(PI*i/n))*.5))
    const v=new Float64Array(n+1)
    for(let i=1;i<n;i++){
     let w=0,z=0
     for(let k=0;k<weights.length;k++){
      const j=i+k-radius,b=weights[k]
      w+=b
      z+=b*(j<0?-h[-j]:j>n?-h[2*n-j]:h[j])
     }
     v[i]=max(.0001,z/w)
    }
    raw.push(v)
   }
   const top=raw[0][n/2],bottom=raw[1][n/2],g=top+bottom
   ext={span:g,offset:(top-bottom)*.5/g}
  }
  function curve(q){
   q=clamp(q,-1,1)
   const u=max(0,1-q*q)
   let half=.5*sqrt(u),mid=0
   if(ext&&u>0){
    const x=Math.acos(-q)*n/PI,j=min(n-1,Math.floor(x)),t=x-j
    const v=lerp(raw[0][j],raw[0][j+1],t),b=lerp(raw[1][j],raw[1][j+1],t)
    half=lerp(half,(v+b)*.5/ext.span,arcMix)
    mid=arcMix*((v-b)*.5/ext.span-ext.offset*u)
   }
   // Corner heights are absolute. The center remains at y=0 with gap eyeH.
   const center=q*p.slant*.5+p.corner*q*q
   const opened=center+eyeH*mid
   const gap=half*eyeH*(1+arch*q-sharpen*q*q)
   return [opened+gap,opened-gap,center-.19*eyeH*u]
  }
  function rim(q,sign,amount=p.blink){
   q=clamp(q,-1,1)
   const r=curve(q)
   return [eyeX+q*eyeW*.5,lerp(r[sign>0?0:1],r[2],amount)]
  }
  return {curve,rim,ext}
 }
 // Six quadratic arcs with shared commissures. The two chains run
 // left to right, so each side of a contact seam keeps its own vertices.
 const opticalControls={lowerInkSpan:[0,1],foreArc:[0,1],foreSweep:[0,.93],foreBulge:[0,.09],chinTipZ:[-.095,.15],irisGlow:[0,1],profileLipDrop:[-.05,.14],irisBand:[0,1],diamond:[0,1],orbitFold:[0,.55],orbitArch:[0,.15],toothPeek:[0,1]}
 for(const [k,v] of Object.entries(opticalControls)){details[k]=0;detailBounds[k]=v}
 const lipLinks=[[0,1],[1,2],[2,3],[0,4],[4,5],[5,3]]
 const lipKeys=['lipTrace','lipSpan','lipShift']
 Object.assign(details,{lipTrace:0,lipSpan:0,lipShift:0})
 Object.assign(detailBounds,{lipTrace:[0,1],lipSpan:[0,.65],lipShift:[-.16,.16]})
 for(let i=0;i<12;i++)for(const d of ['X','Y']){
  const k='lipPt'+i+d
  lipKeys.push(k);details[k]=0;detailBounds[k]=d==='X'?[-1.5,1.5]:[-1,1]
 }
 function lipLine(p){
  const w=p.mouth,top=-p.mouthAt*p.height,shift=p.lipShift
  const q=seq(12,i=>[p['lipPt'+i+'X'],p['lipPt'+i+'Y']])
  const arc=(j,t)=>{
   const [i,k]=lipLinks[j],a=q[i],b=q[j+6],c=q[k],u=1-t
   return [0,1].map(d=>u*u*a[d]+2*u*t*b[d]+t*t*c[d])
  }
  const pose=(s,up)=>{
   const j=min(2,Math.floor(s*3)),t=3*s-j
   const a=arc(j,t),b=arc(j+3,t),f=p.lipSpan>1e-6?p.mouthGap/p.lipSpan:0
   const opened=p.lipSpan>1e-6?min(1,f):1
   const x=lerp(s-.5,up?a[0]:b[0],opened)
   const y=p.lipSpan>1e-6?lerp(a[1],b[1],up?0:f):a[1]-(up?0:p.mouthGap*4*s*(1-s))
   return [shift+w*x,top+(p.lipSpan>1e-6?lerp(0,a[1],opened)+(y-a[1]):y)]
  }
  const rows=[true,false].map(up=>seq(55,i=>pose(i/54,up)))
  // Sample gently rounded rolls separately from the exact lip aperture.
  const soft=rows.map(row=>row.map((p,i)=>i&&i<54?mix(p,mix(row[i-1],row[i+1],.5),.48):p))
  const height=(row,x)=>{
   for(let j=1;j<row.length;j++){
    const [x0,y0]=row[j-1],[x1,y1]=row[j]
    if(x>=x0&&x<=x1&&x1>x0)return lerp(y0,y1,(x-x0)/(x1-x0))
   }
   return (x<shift?row[0]:row.at(-1))[1]
  }
  return {rows,at:(x,i)=>height(rows[i],x),roll:(x,i)=>height(soft[i],x)}
 }
 function constrainTrace(p){
  p.smile=0
  p.mouthGap=min(p.mouthGap,.403*p.height,1.42*p.mouth,1.12*(p.lipSpan||.23))
  const rows=lipLine(p).rows.flat(),top=-p.height*p.mouthAt
  const low=min(...rows.map(a=>a[1])),high=max(...rows.map(a=>a[1]))
  const factor=min(1,.386*p.height/max(.001,high-low))
  if(factor<1){
   for(let i=0;i<12;i++)p['lipPt'+i+'Y']*=factor
   p.mouthGap*=factor;p.lipSpan*=factor
  }
  p.mouthAt=clamp(p.mouthAt,.5+factor*(high-top)/p.height,.89+factor*(low-top)/p.height)
  p.lipShift=clamp(p.lipShift,-.09,.09)
  const nominal=p.mouth
  for(const [x,y] of rows){
   const s=abs(x-p.lipShift)/nominal
   if(s>.001){
    const avail=.408*width((y-top)*factor/p.height-p.mouthAt,p)-abs(p.lipShift)
    p.mouth=max(.125,min(p.mouth,avail/s))
   }
  }
 }
 function upperY(p){
  if(p.lipTrace)return -p.mouthAt*p.height
  const clearance=min(.42*(p.mouthAt-p.noseAt)*p.height-.054,.067*p.height-.035)
  const lift=min(.30*max(0,p.mouthGap-.009),max(0,clearance-.48*max(0,p.smile)),max(0,(p.mouthAt-.525)*p.height-max(0,p.smile)))
  return -p.mouthAt*p.height+lift
 }
 function constrainMouth(p){
  p.mouthAt=clamp(p.mouthAt,.523,.756)
  p.smile=clamp(p.smile,-.023,min(.044,(p.mouthAt-.495-.013*smoother(.14,.245,p.mouthGap))*p.height))
  p.mouthGap=clamp(p.mouthGap,0,min(p.mouth*.63,(.84-p.mouthAt)*p.height+min(0,p.smile)))
  // Reserve lateral cheek space even when the jaw tapers very early.
  for(let j=0;j<2;j++){
   for(let i=1;i<=32;i++){
    const u=i/32,t=-p.mouthAt+(p.smile*u*u-p.mouthGap*(.225+.775*sqrt(1-u**2.4)))/p.height
    p.mouth=min(p.mouth,.817*width(t,p)/u)
   }
   p.mouthGap=min(p.mouthGap,p.mouth*.63)
  }
 }
 function fitEnvelope(p){
  // Keep a collar of skin between each opening and the fixed orbital boundary.
  // Test the closed form too so opening/closing does not change the eye width.
  const shape=lids(p)
  let sc=1
  for(let j=0;j<=84;j++){
   const q=cos(j*PI/84),e=shape.curve(q)
   sc=min(sc,.322*p.height/max(.00001,abs(e[0]),abs(e[1]),abs(e[2])),(ordinate(.36,p)-.031)/max(.00001,...e))
  }
  
  let maxWidth=p.eyeW
  for(let j=0;j<=42;j++){
   const q=cos(j*PI/84),e=shape.curve(q),t=min(0,e[1],e[2])*sc/p.height
   maxWidth=min(maxWidth,2*(.949*width(t,p)-.022-p.eyeX)/max(.001,q))
  }
  sc=min(sc,max(.23,maxWidth)/p.eyeW)
  if(sc<1){p.eyeH=max(.074,p.eyeH*sc);p.slant*=sc;p.corner*=sc}
  p.eyeW=max(.23,maxWidth)
 }

 // Cubic depth offsets in units of half face width. Knots track the
 // nose, lip contact and chin. Only the lip contact can break tangency.
 Object.assign(details,{hiddenFore:0,hiddenRoot:0,rootReach:.52})
 Object.assign(detailBounds,{hiddenFore:[0,1],hiddenRoot:[0,1],rootReach:[.12,.76]})
 details.cheekPad=0;detailBounds.cheekPad=[0,1]
 // Bound the corner independently of profile projection. Old presets may
 // carry depths fitted to a drawing whose seam extends onto the cheek.
 const cornerLimit=p=>min(.021,.083*p.mouth)
 details.cornerDepth=0;detailBounds.cornerDepth=[0,.055]
 const profileKeys=Array.from({length:22},(_,i)=>'meridian'+i)
 for(const key of profileKeys){details[key]=0;detailBounds[key]=[-.04,.04]}
 function lipContact(p,line=lipLine(p)){
  if(!p.mouthGap)return x=>line.at(x,0)
  const fraction=clamp((p.profileLipDrop||0)/max(.001,p.lipSpan),.33,.72)
  return x=>lerp(line.roll(x,0),line.roll(x,1),fraction)
 }
 // Normalized stencils keep constant offsets unchanged at both ends.
 const profileBlur=profileKeys.map((_,j)=>{
  const row=[]
  let total=0
  for(let i=max(0,j-4);i<=min(profileKeys.length-1,j+4);i++){
   const w=exp(-((i-j)**2)/8)
   total+=w
   row.push([i,w])
  }
  return row.map(([i,w])=>[i,w/total])
 })
 function profileBasis(p){
  // Map the side-view lip contact into the actual opening. The drawn
  // contact is an observation, not a second crease on the cheek.
  const posed=!!p.lipTrace
  const n=p.noseAt,m=posed?clamp(-lipContact(p)(p.lipShift)/p.height,n+.05,.89):p.mouthAt
  const K=[-.4,-.3,-.15,0,...[.26,.49,.72,.88,.96,1].map(t=>n*t),
   ...[.07,.24,.44,.61,.76,.87,.95,1,1,1].map(t=>n+t*(m-n)),
   ...[.055,.125,.21,.35,.57,.78,.91,1,1.1,1.2].map(t=>m+t*(1-m))]
  // The profile fits the broad support only. Spread the triple knot
  // over the perioral patch so it cannot stamp a second lip on the cheek.
  if(posed){
   for(let j=11;j<=17;j++)K[j]=n+(m-n)*(j-9)/9
   for(let j=18;j<=24;j++)K[j]=m+(1-m)*(j-18)/9
  }
  return (x,y)=>{
   const radial=abs(x)/(.5*p.mouth)
   const fall=smoother(1,.05,radial)
   const blend=gauss(radial,.67)*smoother(2,1,radial)
   const d=-(y-p.smile*radial*radial*smoother(1.55,1,radial)*gauss(y+m*p.height,.09))/p.height
   if(d<=0||d>=1)return []
   const mouth=smoother(n,m,d),tip=smoother(0,n,d)
   const reach=lerp(lerp(.34,.19,tip),.32,mouth)+.39*smoother(m,.93,d)
   if(abs(x)>=reach)return []
   const w=(1-smoother(0,reach,abs(x)))*(1-smoother(posed?.9:.925,1,d))*
    (1-smoother(posed?.066:0,posed?.21:.09,p.mouthGap||0)*smoother(n,m,d))
   let j=3
   while(K[j+1]<=d)j++
   const b=[1,0,0,0]
   for(let r=1;r<=3;r++){
    let carry=0
    for(let i=0;i<r;i++){
     const a=K[j+1-r+i],c=K[j+1+i],t=(d-a)/(c-a)
     const v=b[i];b[i]=carry+v*(1-t);carry=v*t
    }
    b[r]=carry
   }
   const out=[]
   for(let i=0;i<4;i++){
    const k=j-3+i-3
    if(k>=0&&k<profileKeys.length)out.push([profileKeys[k],w*b[i]*(posed?1:k>=13&&k<=15?fall:k===12||k===16?blend:k===11||k===17?.5+.5*blend:1)])
   }
   if(posed&&d>n&&out.length){
    // Carry only the broad depth trend out into the cheek. Around the
    // mouth, local side-view samples can resolve features much smaller
    // than the half-width of the face. Avoid sweeping these into rings.
    const sigma=clamp(0.33*p.mouth,.05,.14)
    const k=smoother(n,n+.58*(m-n),d)*smoother(.93,.72,d)
    const smoothWeight=k*(1-exp(-.5*(x/sigma)**2))
    if(smoothWeight>0){
     const lo=max(0,j-10),hi=min(profileKeys.length-1,j+1)
     const sums=Array(hi-lo+1).fill(0)
     for(let i=0;i<4;i++){
      const index=j-6+i
      if(!profileBlur[index])continue
      const value=w*b[i]
      sums[index-lo]+=value*(1-smoothWeight)
      for(const [neighbor,weight] of profileBlur[index])sums[neighbor-lo]+=value*smoothWeight*weight
     }
     return sums.map((v,i)=>[profileKeys[lo+i],v])
    }
   }
   return out
  }
 }
 // Preset lateral limits and the submental cut are in EarPresets.csv.
   // All distances are fractions of the horizontal eye opening E.
 const lashRanges={
  lashPreset:[0,12,0,'Lash presets'],lashOffsetY:[-.2,.2,0,'Preset height'],lashOffsetZ:[-.2,.2,0,'Preset depth'],
  lashSolid:[1,1,1,'3D lashes (locked)'],lashLead:[.005,.28,.092,'Inner extension'],lashTail:[.015,.55,.322,'Wing length'],
  lashRise:[-.22,.45,.144,'Wing lift'],lashHook:[-.12,.16,-.026,'Wing bend'],
  lashCornerDepth:[.01,.2,.058,"Corner ridge depth"],lashSeat:[0,.13,.02,'Root drop'],lashPeak:[.2,.8,.48,'Ridge position'],
  lashT25:[.025,.34,.160,'Inner width'],lashT50:[.025,.34,.178,'Middle width'],lashT75:[.025,.34,.184,'Outer width'],
  lashH25:[0,.18,.073,'Inner thickness'],lashH50:[0,.18,.097,'Middle thickness'],lashH75:[0,.18,.087,'Outer thickness'],
  lashD25:[.025,.34,.126,'Inner projection'],lashD50:[.025,.34,.152,'Middle projection'],lashD75:[.025,.34,.174,'Outer projection'],
  lowerFrom:[0,1,.24,'Lower start'],lowerTo:[0,1,.78,'Lower end'],lowerWidth:[0,.08,.022,'Lower width'],
  lashFork:[0,.36,.104,'Second wing length'],forkRise:[-.25,.28,.015,'Second wing lift']
 }
 const tuftDefaults=[[.55,.068,.102,.066,-.009],[.869,.137,.15,.106,-.009],[.35,0,0,.047,0],[.68,0,0,.06,0],
  [.493,.015,-.078,.039,-.004],[.608,.056,-.099,.053,-.004],[.767,.102,-.081,.061,-.004],[.32,0,0,.026,0],[.93,0,0,.03,0]]
 const tuftFields=['U','X','Y','W','B']
 for(const [i,row] of tuftDefaults.entries())tuftFields.forEach((k,j)=>{
  const [lo,hi]=[[.025,.985],[-.32,.38],[-.32,.32],[.004,.17],[-.12,.12]][j]
  lashRanges['tuft'+i+k]=[lo,hi,row[j],(i<4?'Top '+(i+1):'Below '+(i-3))+' · '+['Root position','Tip X','Tip height','Root width','Bend'][j]]
 })
 for(const [k,[lo,hi,v]] of Object.entries(lashRanges)){details[k]=v;detailBounds[k]=[lo,hi]}
 // Animake: source lineage of embedded preset mesh arrays is unconfirmed. Retain procedural preset 0 only.
 const presetLashes=[]
 // Each pair stores eye-relative XYZ and indexed triangles, independently for each side.
 // Matched open eyes retain preset proportions and topology.
 const lashReferences=[{"eyeX":0.54951,"eyeW":0.557405,"eyeH":0.384545,"corner":0.008929,"slant":0.138845,"arch":0,"sharpen":0,"arcMix":1,"arcSoft":0.41,"upX1":0.065,"upX2":0.854057,"upH1":0.314316,"upH2":0.319611,"upT1":0.012,"upT2":0.340912,"upT3":0.988,"upB1":0.231571,"upB2":0.711802,"upB3":0.213639,"loX1":0.182873,"loX2":0.79694,"loH1":0.357395,"loH2":0.491379,"loT1":0.17986,"loT2":0.775949,"loT3":0.766779,"loB1":0.281248,"loB2":0.618824,"loB3":0.319593},{"eyeX":0.574008,"eyeW":0.547801,"eyeH":0.346996,"corner":0.082197,"slant":0.078836,"arch":0,"sharpen":0,"arcMix":1,"arcSoft":0.41,"upX1":0.31733,"upX2":0.630068,"upH1":0.523606,"upH2":0.419816,"upT1":0.097027,"upT2":0.012244,"upT3":0.448763,"upB1":0.459924,"upB2":0.671871,"upB3":0.389453,"loX1":0.209341,"loX2":0.768217,"loH1":0.433395,"loH2":0.529612,"loT1":0.012,"loT2":0.763369,"loT3":0.857904,"loB1":0.325137,"loB2":0.541131,"loB3":0.461209},{"eyeX":0.598929,"eyeW":0.548664,"eyeH":0.339222,"corner":0.056112,"slant":0.141731,"arch":0,"sharpen":0,"arcMix":1,"arcSoft":0.41,"upX1":0.065,"upX2":0.647855,"upH1":0.323749,"upH2":0.442941,"upT1":0.012,"upT2":0.303308,"upT3":0.963446,"upB1":0.272029,"upB2":0.634374,"upB3":0.12711,"loX1":0.167404,"loX2":0.701465,"loH1":0.389496,"loH2":0.571298,"loT1":0.119193,"loT2":0.507566,"loT3":0.812087,"loB1":0.365159,"loB2":0.478518,"loB3":0.474622},{"eyeX":0.58569,"eyeW":0.519555,"eyeH":0.275263,"corner":0.021699,"slant":0.116801,"arch":0,"sharpen":0,"arcMix":1,"arcSoft":0.41,"upX1":0.134931,"upX2":0.741329,"upH1":0.40386,"upH2":0.318274,"upT1":0.012,"upT2":0.377595,"upT3":0.461032,"upB1":0.28377,"upB2":0.700921,"upB3":0.187081,"loX1":0.198316,"loX2":0.756062,"loH1":0.366974,"loH2":0.530358,"loT1":0.14309,"loT2":0.90766,"loT3":0.823667,"loB1":0.350485,"loB2":0.61452,"loB3":0.505105},{"eyeX":0.620315,"eyeW":0.575021,"eyeH":0.422734,"corner":0.055596,"slant":0.016547,"arch":0,"sharpen":0,"arcMix":1,"arcSoft":0.41,"upX1":0.274151,"upX2":0.738305,"upH1":0.434868,"upH2":0.367166,"upT1":0.067294,"upT2":0.51702,"upT3":0.672806,"upB1":0.194776,"upB2":0.597201,"upB3":0.186558,"loX1":0.260101,"loX2":0.798734,"loH1":0.491413,"loH2":0.481296,"loT1":0.013636,"loT2":0.841642,"loT3":0.963037,"loB1":0.44866,"loB2":0.520658,"loB3":0.304641},{"eyeX":0.552538,"eyeW":0.537193,"eyeH":0.310524,"corner":-0.01319,"slant":-0.058815,"arch":0,"sharpen":0,"arcMix":1,"arcSoft":0.41,"upX1":0.105381,"upX2":0.935,"upH1":0.469113,"upH2":0.206977,"upT1":0.397992,"upT2":0.475217,"upT3":0.988,"upB1":0.444523,"upB2":0.66749,"upB3":0.177278,"loX1":0.12363,"loX2":0.697801,"loH1":0.479099,"loH2":0.493957,"loT1":0.087303,"loT2":0.136249,"loT3":0.81185,"loB1":0.491305,"loB2":0.516887,"loB3":0.358623},{"eyeX":0.601608,"eyeW":0.565339,"eyeH":0.301653,"corner":0.011661,"slant":0.051504,"arch":0,"sharpen":0,"arcMix":1,"arcSoft":0.41,"upX1":0.080744,"upX2":0.743279,"upH1":0.324572,"upH2":0.361991,"upT1":0.14377,"upT2":0.421187,"upT3":0.606576,"upB1":0.27537,"upB2":0.676627,"upB3":0.250348,"loX1":0.242432,"loX2":0.931493,"loH1":0.386841,"loH2":0.37283,"loT1":0.085727,"loT2":0.898551,"loT3":0.979554,"loB1":0.304543,"loB2":0.70105,"loB3":0.440371},{"eyeX":0.556718,"eyeW":0.600502,"eyeH":0.25245,"corner":0.057129,"slant":0.098133,"arch":0,"sharpen":0,"arcMix":1,"arcSoft":0.41,"upX1":0.236309,"upX2":0.738498,"upH1":0.394063,"upH2":0.37204,"upT1":0.012,"upT2":0.521119,"upT3":0.513076,"upB1":0.148294,"upB2":0.618512,"upB3":0.235339,"loX1":0.248509,"loX2":0.878883,"loH1":0.393147,"loH2":0.508937,"loT1":0.061975,"loT2":0.915017,"loT3":0.934366,"loB1":0.414011,"loB2":0.682566,"loB3":0.088657},{"eyeX":0.597439,"eyeW":0.523606,"eyeH":0.351566,"corner":0.044157,"slant":0.003375,"arch":0,"sharpen":0,"arcMix":1,"arcSoft":0.41,"upX1":0.065,"upX2":0.693896,"upH1":0.261433,"upH2":0.421333,"upT1":0.109815,"upT2":0.438837,"upT3":0.483756,"upB1":0.296314,"upB2":0.647605,"upB3":0.28836,"loX1":0.164766,"loX2":0.706926,"loH1":0.476779,"loH2":0.485324,"loT1":0.040791,"loT2":0.301045,"loT3":0.702423,"loB1":0.253069,"loB2":0.523302,"loB3":0.443182},{"eyeX":0.582862,"eyeW":0.51702,"eyeH":0.262267,"corner":0.040568,"slant":0.07141,"arch":0,"sharpen":0,"arcMix":1,"arcSoft":0.41,"upX1":0.192081,"upX2":0.776346,"upH1":0.406546,"upH2":0.343693,"upT1":0.106326,"upT2":0.433276,"upT3":0.522628,"upB1":0.270397,"upB2":0.63899,"upB3":0.248283,"loX1":0.213072,"loX2":0.811745,"loH1":0.433698,"loH2":0.479244,"loT1":0.028707,"loT2":0.669708,"loT3":0.521691,"loB1":0.371783,"loB2":0.560133,"loB3":0.455657},{"eyeX":0.532044,"eyeW":0.467868,"eyeH":0.227985,"corner":0.021496,"slant":0.113246,"arch":0,"sharpen":0,"arcMix":1,"arcSoft":0.41,"upX1":0.093995,"upX2":0.80466,"upH1":0.289382,"upH2":0.349996,"upT1":0.022047,"upT2":0.51236,"upT3":0.9502,"upB1":0.209728,"upB2":0.673187,"upB3":0.141215,"loX1":0.078069,"loX2":0.859529,"loH1":0.271669,"loH2":0.553249,"loT1":0.1747,"loT2":0.824851,"loT3":0.946985,"loB1":0.252521,"loB2":0.666754,"loB3":0.385813},{"eyeX":0.575414,"eyeW":0.555611,"eyeH":0.216456,"corner":0.012403,"slant":0.041307,"arch":0,"sharpen":0,"arcMix":1,"arcSoft":0.41,"upX1":0.25,"upX2":0.731901,"upH1":0.438934,"upH2":0.352725,"upT1":0.49942,"upT2":0.426432,"upT3":0.560343,"upB1":0.317864,"upB2":0.610004,"upB3":0.207887,"loX1":0.144561,"loX2":0.730434,"loH1":0.35319,"loH2":0.573253,"loT1":0.367954,"loT2":0.012,"loT3":0.57828,"loB1":0.344599,"loB2":0.404472,"loB3":0.45455}]
 function buildPresetLash(g,s,p,a,ink){
  const [vertices,triangles,normals]=presetLashes[p.lashPreset-1][s>0?0:1]
  const E=p.eyeW,left=p.eyeX-.5*E
  const {curve}=lids(p),ref=lashReferences[p.lashPreset-1],rest=lids(ref).curve
  // Register both edges independently. When the lid proportions are
  // unchanged (including uniform scale), this is the identity.
  const delta=u=>{
   const q=clamp(2*u-1,-1,1),[hi,lo]=curve(q),[H,L]=rest(q)
   return [H/ref.eyeW,L/ref.eyeW,hi/E-H/ref.eyeW,lo/E-L/ref.eyeW]
  }
  const change=max(...seq(25,i=>max(...delta(i/24).slice(2).map(abs))))
  const fitting=smooth(.0001,.075,change)
  function offset(u,v){
   if(change<1e-8)return 0
   const x=clamp(u,.022,.978)
   let value=0
   for(let i=-2;i<=2;i++){
    const [h,l,up,down]=delta(clamp(x+i*.022,.012,.988))
    const r=clamp((v-l)/max(.01,h-l),0,1)
    value+=(3-abs(i))*lerp(down,up,r)
   }
   return value/9
  }
  const positions=vertices.map(([u,v,d])=>{
   const q=clamp(2*u-1,-1,1),[hi,lo,shut]=curve(q)
   const x=left+u*E,y=E*(v+offset(u,v))
   const close=shut+(.006*(y-(hi+lo)/2)+.49*(y-clamp(y,lo,hi))-.028*E)
   return [x,lerp(y,close,p.blink)+E*p.lashOffsetY,E*d]
  })
  // Fit a smooth depth field to the inside of the lash, not to tips
  // or to the other lid. Translate the whole section together in Z.
  const N=32
  const section=(i,upper)=>{
   const u=clamp(i/N,.014,.986),x=left+E*u
   const hi=a.rim(2*u-1,1)[1],lo=a.rim(2*u-1,-1)[1]
   const base=upper?hi:lo
   let back=Infinity,face=-Infinity
   for(const tri of triangles){
    // Sample each shared edge once, from the smaller X coordinate.
    // Reversed triangles on the other side use the same local frame.
    for(let k=0;k<3;k++){
     const r=positions[tri[k]],t=positions[tri[(k+1)%3]]
     if(r[0]>x||t[0]<=x)continue
     const f=(x-r[0])/(t[0]-r[0]),y=lerp(r[1],t[1],f)
     const dy=(y-base)*(upper?1:-1)
     if(dy< -min(E*.079,(hi-lo)*.46)||dy>E*(upper?.15:.08))continue
     const d=lerp(r[2],t[2],f)-a.at(x,y)
     face=max(face,d)
     back=min(back,d+max(0,-dy)*1.42)
    }
   }
   // Leave the crest visible on fine, open strips.
   return !Number.isFinite(back)?Infinity:min(back,face-(upper?.018:.004)*E)
  }
  const fit=upper=>{
   const values=seq(N+1,i=>section(i,upper))
   if(!values.some(Number.isFinite))return null
   let h=values.map((v,i)=>{
    if(Number.isFinite(v))return v
    for(let j=1;j<=N;j++){
     if(Number.isFinite(values[i-j]))return values[i-j]
     if(Number.isFinite(values[i+j]))return values[i+j]
    }
   })
   for(let pass=0;pass<3;pass++)h=h.map((v,i)=>{
    const l=h[max(0,i-1)],r=h[min(N,i+1)]
    return lerp(v,(l+r)*.5,.56)
   })
   return u=>{
    const k=clamp(u,0,1)*N,j=min(N-1,Math.floor(k))
    return lerp(h[j],h[j+1],k-j)
   }
  }
  const upperDepth=fit(true),lowerDepth=fit(false)
  const top=upperDepth||lowerDepth||(()=>0),bottom=lowerDepth||top
  const depths=positions.map(([x,y,z])=>z-a.at(x,y)).sort((a,b)=>a-b)
  const low=depths[Math.floor(.09*(depths.length-1))]-.022*E
  for(const [x,y,z] of positions){
   const u=(x-left)/E,q=clamp(2*u-1,-1,1)
   const [hi,lo,line]=curve(q),mid=lerp((hi+lo)*.5,line,p.blink)
   const span=max(.03*E,.26*(hi-lo)*(1-p.blink))
   const t=smooth(-span,span,y-mid)
   const depth=lerp(bottom(u),top(u),t)
   g.add([s*x,y,z-max(depth,low)+E*(p.lashOffsetZ-lerp(.0005,.009,t))],ink)
  }
  for(const f of triangles)g.f.push(f.slice())
  g.tangents=norm=>{
   const mix=max(.65,smooth(0,.55,p.blink),fitting)
   for(let i=0;i<norm.length;i+=3){
    const x=lerp(normals[i],norm[i],mix),y=lerp(normals[i+1],norm[i+1],mix),z=lerp(normals[i+2],norm[i+2],mix)
    const len=hypot(x,y,z)
    if(len>1e-6){norm[i]=x/len;norm[i+1]=y/len;norm[i+2]=z/len}
   }
  }
  g.presetId=p.lashPreset
  return lashProfile(p,a).at
 }

 function lashProfile(p,a){
  const E=p.eyeW,left=p.eyeX-.5*E,open=1-p.blink
  const lid=u=>a.rim(2*u-1,1)[1]
  const root=u=>lid(u)-(p.lashSeat*(.4+.6*open)+.021*p.blink)*E
  const soft=(u,k)=>{
   const a=p[k+'25'],b=p[k+'50'],c=p[k+'75'],m=(b-a)*(c-b)>0?2*(b-a)*(c-b)/(c-a):0
   const t=clamp(4*(u<.5?u-.25:u-.5),0,1)
   return u<.5?lerp(a,b,smooth(0,1,t))-m*t*t*(1-t):lerp(b,c,smooth(0,1,t))+m*t*(1-t)**2
  }
  // Blend across the canthi. The wing continues the tangent of the lid
  // instead of following the vertical end of the opening into the temple.
  // Continue in the direction of the canthus. Skin depth outside the
  // opening turns abruptly towards the temple and is not a wing guide.
  const cornerZ=a.at(left+E,lid(1))
  function at(u){
   const x=left+u*E,v=clamp(u,0,1),w=E*(.69+.31*open),t=soft(v,'lashT')*w
   const tip=lid(1)+p.lashRise*w
   let y=root(v),h=t,fade=1
   if(u<.25){
    // The taper changes width, not the location of the lid contact.
    const f=clamp((u+p.lashLead)/(.25+p.lashLead),0,1)
    fade=f*(2-f);h*=fade
    if(u<.065){
     const dy=clamp((root(.065)-root(.025))/.04,-.7*E,1.45*E)
     const lead=root(.025)+dy*(u-.025)+max(0,-u)**2*.31*dy/p.lashLead-max(0,root(.025)-dy*.025-root(0)-.010*E)*smoother(.04,0,u)
     y=lerp(lead,root(v),smoother(.008,.065,u))
     // A tall inner corner can rise faster than the tapered strip.
     if(u>=0)y=clamp(y,lid(u)-.76*h,lid(u)-min(.012*E,.25*h))
    }
   }else if(u>.75){
    const d=.25+p.lashTail,f=clamp((u-.75)/d,0,1)
    const slope=clamp((root(.763)-root(.737))/.026,-1.3*E,1.3*E)
    const wing=lerp(root(.75),tip,f)+(slope*d-(tip-root(.75)))*f*(1-f)**2+w*p.lashHook*6*f*f*(1-f)
    y=lerp(root(v),wing,smoother(.79,.94,u))
    fade=1-f*f;h*=fade
   }
   const baseY=lid(v),baseZ=a.at(left+v*E,baseY)
   const turn=smoother(.86,1.08,u),reach=cornerZ+E*(.012-.12*(u-1))
   const field=Y=>{const raw=a.at(x,Y);return lerp(raw,max(raw,reach),turn)}
   const floor=field(y),roof=field(y+h),mid=field(y+h*p.lashPeak)
   const pad=.005*E
   const seatBias=.009*E*smooth(-p.lashLead,0,u)*smooth(.99,.81,u)
   const z0=floor+pad-seatBias,z1=roof+pad-seatBias
   const peak=max(mid+pad*2,lerp(z0,z1,p.lashPeak)+.008*E,lerp(baseZ,reach,turn)+soft(v,'lashD')*w)
   // Thickness is the distance normal to the seating chord in the YZ
   // section. A zero station delegates that station to the depth guide.
   const seat=lerp(z0,z1,p.lashPeak)
   const manual=max(seat+.005*E,lerp(mid+pad*1.8,peak,fade))
   const chord=hypot(h,z1-z0),ratio=chord/max(h,E*.0001)
   const thickness=soft(v,'lashH')
   const weight=lerp(+(v<.5?p.lashH25>0:p.lashH50>0),+(v<.5?p.lashH50>0:p.lashH75>0),smooth(0,1,4*(v<.5?v-.25:v-.5)))
   const reachH=min(thickness/max(weight,.0001)*w*fade*ratio,h*.88,.132*w*fade)
   const fitted=max(seat+reachH,mid+.009*E*fade,seat+.001*E)
   const z=lerp(manual,fitted,weight)
   return {x,y,h,z0,z1,z,baseY,baseZ,u}
  }
  return {at,E,left}
 }
 function branchPattern(input,seed,fixed=[]){
  const p=limit(input),reserved=new Set(fixed)
  for(const k in lashRanges){
   if(!reserved.has(k)&&(k.startsWith('tuft')||k==='lashFork'||k==='forkRise'))
    p[k]=seed[k]??details[k]
  }
  p.lashPreset=0
  return limit(p)
 }
 function buildLash(g,s,p,a,col){
  const {at,E,left}=lashProfile(p,a),peak=p.lashPeak
  const add=(x,y,z,c=col)=>g.add([x*s,y,z],c)
  const shade=mix(col,[.53,.31,.43],.11)
  const U=[...seq(6,i=>-p.lashLead*(1-i/6)),...seq(49,i=>i<6?(i/6)**1.65/8:i/48),...seq(10,i=>1+p.lashTail*(i+1)/10)]
  // Lid edge, projecting crest and upper edge. Each end is one vertex.
  const A=46,K=54,B=62,span=B-A,rows=[],rail=[]
  // Preserve the diagonal under reflection, including in triangle exports.
  const facet=(a,b,c,d)=>g.f.push(s<0?[a,d,c,b]:[a,b,c,d])
  const upperBand=[],innerBand=[],lowerBand=[],outerBand=[]
  const upper=new Set()
  g.lashUpper=upper
  const shut=smoother(.52,1,p.blink)
  for(let i=43;i<64;i++){
   const u=i<=46?lerp(.75,.962,(i-42)/4):i<=54?lerp(.962,1,(i-46)/8):
    i<=62?lerp(1,1+.14*p.lashTail,(i-54)/8):1+lerp(.14,1,(i-62)/2)*p.lashTail
   U[i]=lerp(U[i],u,shut)
  }
  // Work in a sheared frame aligned to the ventral edge. All three
  // sides of a section move on the same plane regardless of lid tilt.
  const start=at(U[A]),end=at(U[B])
  const baseline=x=>lerp(start.y,end.y,(x-start.x)/(end.x-start.x))
  for(const [i,u] of U.entries()){
   const {x,y:raw,h,z0,z1,z}=at(u)
   const y=i>=A&&i<=B?lerp(min(baseline(x),raw+.61*h*peak),raw,shut):raw
   const row=[add(x,y,z0)]
   if(i&&i<U.length-1)row.push(add(x,raw+peak*h,z,shade),add(x,raw+h,z1))
   rows.push(row)
   const t=i<=K?(u-U[A])/(1-U[A]):(U[B]-u)/(U[B]-1)
   const ramp=max(t,0)
   rail[i]=i===K?row[1]:t>0?add(x,lerp(y,raw+peak*h,ramp),lerp(z0,z,ramp)):row[0]
   if(!i)continue
   const prev=rows[i-1]
   if(i===1)g.center(row,prev[0],s<0)
   else if(row.length===1)g.center(prev,row[0],s>0)
   else{
    // Leave a single socket on the underside. Both skins reuse its edges.
    if(i===K||i===K+1){
     const tri=i===K?[rail[i-1],row[1],prev[1]]:[prev[1],rail[i],row[1]]
     if(s<0)[tri[1],tri[2]]=[tri[2],tri[1]]
     g.f.push(tri)
    }else facet(rail[i-1],rail[i],row[1],prev[1])
    if(i>=7&&i<=54)upperBand.push(g.f.length)
    if(i>=7&&i<=A)innerBand.push(g.f.length-1)
    upper.add(g.f.length)
    facet(prev[1],row[1],row[2],prev[2])
    facet(prev[2],row[2],row[0],prev[0])
   }
  }
  upper.add(1);upper.add(g.f.length-2)
  g.lashRows=rows
  const root=rows.slice(A,B+1).map(r=>r[0]).concat(rail.slice(A+1,B).reverse())
  const corners=r=>[r[0],r[span],r[span+B-K]]
  const corner=[corners(root)]
  const low=min(...U.slice(A,B+1).map(u=>at(u).y))
  const join=p.lowerWidth>0&&p.lowerTo>p.lowerFrom
  const stroke=join?max(.001,p.lowerWidth)*E*(1-.91*p.blink):0
  // Limit the returning line to the underside of the actual interpolated
  // lid, even when the eye closes and both anatomical rims coincide.
  const lowerY=u=>{
   const k=U.findIndex(x=>x>=u)
   const y=lerp(g.v[rows[k-1][0]][1],g.v[rows[k][0]][1],(u-U[k-1])/(U[k]-U[k-1]))
   return min(a.rim(2*u-1,-1)[1]+.004*E*(1-p.blink),y-.003*E)
  }
  const requestedOpen=max(clamp(p.lowerTo,.775,.89),lerp(p.lowerFrom,1,.46))
  const requestedEnd=join?max(lerp(clamp(p.lowerTo,.775,.89),.932,shut),lerp(p.lowerFrom,1,.46)):lerp(.86,.932,shut)
  // A descending corner can lie below the lower lid during closure.
  // Move the turn towards the canthus rather than cutting across it.
  const sweepBase=x=>lerp(baseline(x),low,shut)
  const depthAt=u=>sweepBase(left+E*u)-lowerY(u)
  const turnGap=depthAt(1)-depthAt(requestedEnd)
  const endU=lerp(requestedEnd,max(requestedEnd,.992),smooth(-.061,.006,turnGap))
  const tipY=min(lowerY(endU),low-lerp(.038,.017,shut)*E,sweepBase(left+E*endU)-depthAt(1)-.008*E)
  const drop=low-tipY,bow=min(.119*E,.31*drop)
  let prior=root,areaLimit=Infinity
  const tipX=left+E*endU,tipZ=a.at(tipX,tipY)+.006*E,steps=16
  // Intersect the actual 84-edge lid with each sheared section, so even a
  // low outer canthus and a tall lid stay inside the descending fork.
  const rim=seq(84,i=>{
   const [x,y]=a.rim(cos(TAU*i/84),i>42?-1:1)
   return [x,sweepBase(x)-y]
  })
  const dropAtTip=sweepBase(tipX)-tipY
  function outsideAt(d){
   let xmax=-Infinity
   for(let i=0;i<84;i++){
    const [x,y]=rim[i],[u,v]=rim[(i+1)%84]
    if((y>d)!==(v>d))xmax=max(xmax,lerp(x,u,(d-y)/(v-y)))
   }
   return xmax
  }
  const sections=[{x:start.x,right:end.x}]
  for(let j=1;j<=steps;j++){
   const t=j/steps,ease=t*t*(2-t),fraction=lerp(t,ease,.88)
   const inner=lerp(start.x,tipX,t)+4*bow*t*(1-t)
   const out=lerp(end.x,tipX,t)+bow*4*t*(1-t)*(.43*t-.15)
   const mouth=outsideAt(dropAtTip*fraction)
   const follow=Number.isFinite(mouth)&&mouth>=left+.71*E?smooth(0,.26,t)*smooth(1,.956,t):0
   const edgeX=Number.isFinite(mouth)?mouth:out
   const room=E*(.057+.045*(1-t))*(1-t)+.2*stroke
   const x=lerp(inner,edgeX-room,follow*smooth(0,.52,t)*smooth(1,.83,t)*(1-shut))
   const right=lerp(out,max(out,edgeX+E*.014+.52*stroke),follow)
   sections.push({x,right,edgeX,follow,t,fraction})
  }
  // Smooth the sweep in the plane of the lid, with a one-sided
  // constraint so the outer side always clears the curved aperture.
  for(let it=0;it<6;it++){
   const last=sections.map(r=>({...r}))
   for(let j=1;j<steps;j++){
    const v=sections[j],a=last[j-1],b=last[j+1]
    v.x=lerp(v.x,(a.x+b.x)*.5,.64)
    v.right=max(lerp(v.right,(a.right+b.right)*.5,.68),lerp(v.right,v.edgeX+E*.012,v.follow))
   }
  }
  for(let j=1;j<steps+(join?1:0);j++){
   const {x,right,t,fraction}=sections[j]
   const width=max(right-x,.22*(end.x-start.x)*(1-t))+.47*stroke*t*t
   const edge=(X,Z)=>{
    const Y=sweepBase(X)-dropAtTip*fraction
    const arc=lerp(Z,tipZ,t)-.39*bow*4*t*(1-t)
    const bed=a.at(X,Y)+E*(.005+.002*(1-t))
    const z=lerp(bed,max(arc,bed),smoother(.99,1.22,(X-left)/E))
    // Follow the seating plane through the turn. Pulling this ring
    // straight toward the temple can cut through a thin wing's back.
    const rootDepth=at((X-left)/E).z0
    return [s*X,Y,lerp(rootDepth,z,smoother(0,.19,t))]
   }
   const inside=edge(x,start.z0),outside=edge(x+width,end.z0)
   // A long chord around the outer corner can otherwise pass through the
   // convex temple, leaving a skin-coloured hole in the wing.
   let lift=0
   for(let k=1;k<8;k++){
    const v=mix(inside,outside,k/8)
    lift=max(lift,a.at(s*v[0],v[1])+.004*E-v[2])
   }
   inside[2]+=lift;outside[2]+=lift
   const f=lerp((1-U[A])/(U[B]-U[A]),.49,smooth(0,.5,t))
   const ridge=mix(inside,outside,f)
   const rootZ=g.v[rail[K]][2]-lerp(start.z0,end.z0,f)
   const rise=lerp(max(.01*E,rootZ),E*p.lashCornerDepth*(1-.65*p.blink),smooth(0,.36,t))*(1-t)**.84+.25*stroke*t*t
   // A compressed junction must not flare again during a blink.
   const height=min(rise,areaLimit/width)
   areaLimit=.985*width*height
   ridge[2]+=height
   const ring=root.map((_,i)=>{
    const u=U[i<=span?A+i:A+2*span-i]
    const v=i<span?mix(inside,outside,(u-U[A])/(U[B]-U[A])):
     u>1?mix(outside,ridge,(U[B]-u)/(U[B]-1)):mix(inside,ridge,(u-U[A])/(1-U[A]))
    return g.add(v,col)
   })
   // Pair diagonals on both sides of the fork, also on mirrored eyes.
   for(let k=0;k<ring.length;k++){
    if(j>=2&&k===span)outerBand.push(g.f.length)
    const n=(k+1)%ring.length
    const q=[prior[k],prior[n],ring[n],ring[k]]
    if(k>=span)q.push(q.shift())
    if(s<0)[q[1],q[3]]=[q[3],q[1]]
    if(j===1&&s<0)g.f.push([q[0],q[2],q[3]],[q[0],q[1],q[2]])
    else if(j===1)g.f.push([q[0],q[1],q[2]],[q[0],q[2],q[3]])
    else g.f.push(q)
   }
   corner.push(corners(ring))
   prior=ring
  }
  // With a lower stroke, change sweep direction once, then follow the lid.
  // The first ring is shared with the descending branch, including its ridge.
  g.lashCorner=corner
  if(join){
   const lowerRows=[corner.at(-1)]
   const u0=(g.v[prior[0]][0]*s-left)/E
   const steps=36
   for(let j=1;j<steps;j++){
    const t=j/steps,u=lerp(u0,p.lowerFrom,t),x=left+E*u
    const y=min(lowerY(u),lerp(tipY-.15*stroke,lowerY(u),smooth(.033,.22,t)))
    const w=stroke*(.54+.46*sin(PI*t)**1.2)*min(1,7*(1-t))
    const z=a.at(x,y)+E*(.005+.001*(1-smooth(.08,.32,t)))
    const row=[add(x,y,z),add(x,y-w,z),add(x,y-w*.48,z+.52*w)]
    if(j===1){
     // Collapse the collinear samples along each side only after the turn.
     for(const [k,from,to] of [[0,0,span],[1,span,span+B-K],[2,span+B-K,2*span]]){
      const a=row[k],b=row[(k+1)%3],m=(from+to)>>1
      for(let l=from;l<to;l++){
       const c=prior[l],d=prior[(l+1)%prior.length]
       if(l===m)facet(c,d,b,a)
       else g.f.push(s<0?[c,l<m?a:b,d]:[c,d,l<m?a:b])
      }
     }
    }else for(let k=0;k<3;k++){
     if(k===1)lowerBand.push(g.f.length)
     const n=(k+1)%3
     facet(prior[k],prior[n],row[n],row[k])
    }
    prior=row
    lowerRows.push(row)
   }
   const x=left+E*p.lowerFrom,y=lowerY(p.lowerFrom),tip=add(x,y,a.at(x,y)+.005*E)
   g.center(prior,tip,s<0)
   lowerRows.push([tip])
   g.lashLower=lowerRows
  }else{
   const tip=add(tipX,tipY,tipZ)
   g.center(prior,tip,s<0)
   corner.push([tip])
  }
  // Replace a run of adjacent facets with a tapered branch. Only the
  // outside perimeter remains, so the parent and branch share their roots.
  const removed=new Set(),branches=[]
  g.branches=branches
  const local=i=>{const [x,y,z]=g.v[i];return [s*x,y,z]}
  const position=id=>{
   const face=g.f[id]
   return face.slice().sort((a,b)=>a-b).reduce((v,k)=>add3(v,local(k)),[0,0,0]).map(n=>n/face.length)
  }
  function sprout(index,band,station,count,tip,bend,width,kind){
   let start=-1,best=Infinity
   for(count=min(count,band.length);count>0;count--){
    for(let i=0;i+count<=band.length;i++){
     if(band.slice(i,i+count).some(j=>removed.has(j)))continue
     const d=abs(i+.5*(count-1)-station)
     if(d<best){best=d;start=i}
    }
    if(start>=0)break
   }
   if(start<0)return
   const edges=new Map()
   for(const j of band.slice(start,start+count)){
    removed.add(j)
    const f=g.f[j]
    for(let k=0;k<4;k++){
     const a=f[k],b=f[(k+(s<0?3:1))%4]
     if(!edges.delete(b+','+a))edges.set(a+','+b,[a,b])
    }
   }
   const links=new Map(edges.values())
   const root=[min(...links.keys())]
   while(root.length<links.size)root.push(links.get(root.at(-1)))
   const pts=root.map(local)
   const center=pts.reduce(add3,[0,0,0]).map(v=>v/pts.length)
   const [x,y,z]=center,dx=tip[0]-x,dy=tip[1]-y
   const d=max(.00001*E,hypot(dx,dy)),nx=-dy/d,ny=dx/d
   const firstFace=g.f.length,litBranch=upper.has(band[start])
   const high=kind==='upper',outside=kind==='corner'
   const extent=min(.12*E,max(.012*E,d*(high?.51:outside?.37:.29)))
   const rings=[root]
   // The leading ridge continues the parent's relief. Bend and width
   // are relative to the direction of the branch in the frontal plane.
   const sides=pts.map(v=>(v[0]-x)*nx+(v[1]-y)*ny)
   const span=max(.001*E,max(...sides)-min(...sides))
   const taper=clamp(width/span,.45,1.38)
   const coord=t=>{
    const b=4*t*(1-t)*bend,X=x+dx*t+nx*b,Y=y+dy*t+ny*b
    const lift=extent*t*(1.35-.35*t)
    return [X,Y,max(z+lift,a.at(X,Y)+.006*E)]
   }
   for(const t of [.17,.4,.64,.84]){
    const c=coord(t),w=(1-t)**1.23
    const ring=pts.map((v,j)=>{
     const side=sides[j]*(taper-1)*smooth(0,.4,t)
     const X=c[0]+w*(v[0]-x+nx*side),Y=c[1]+w*(v[1]-y+ny*side)
     const Z=c[2]+w*(v[2]-z)
     return add(X,Y,Z,mix(g.c[root[j]],col,t))
    })
    const prev=rings.at(-1)
    for(let j=0;j<root.length;j++){
     const next=(j+1)%root.length
     facet(prev[j],prev[next],ring[next],ring[j])
    }
    rings.push(ring)
   }
   const end=add(...coord(1))
   g.center(rings.at(-1),end,s<0)
   if(litBranch)for(let j=firstFace;j<g.f.length;j++)upper.add(j)
   branches.push({index,kind,rings,end})
  }
  // A secondary wing leaves the actual outer face of the descending
  // corner. Its attachment stays on the same rows during a blink.
  if(p.lashFork>0){
   const j=5,base=position(outerBand[j])
   sprout(9,outerBand,j,3,[base[0]+p.lashFork*E,base[1]+p.forkRise*E],-.012*E,.074*E,'corner')
  }
  for(let i=0;i<9;i++){
   const [u,dx,dy,width,bend]=tuftFields.map(k=>p['tuft'+i+k])
   if(hypot(dx,dy)<.00001)continue
   const b=at(u),up=i<4,x=b.x,y=up?b.y+.71*b.h:a.rim(2*u-1,-1)[1]+.003*E
   const scale=E*(1-(up?.29:.87)*p.blink)
   const target=[x+scale*dx,y+scale*dy]
   if(up){
    const band=dy<0?innerBand:upperBand
    sprout(i,band,48*u-.5,max(1,Math.round(width*48)),target,bend*scale,width*scale,'upper')
   }else if(join){
    const range=max(.05,requestedOpen-p.lowerFrom)
    const t=clamp((requestedOpen-u)/range,0,1)
    if(u>requestedOpen+.035){
     sprout(i,outerBand,11,2,target,bend*scale,width*scale,'corner')
    }else sprout(i,lowerBand,t*36-1.5,clamp(Math.round(width*36/range),1,5),target,bend*scale,width*scale,'lower')
   }else{
    // A bare lower lid has no parent strip. Seat an isolated, sealed
    // triangular tuft directly in the skin without drawing a lower line.
    const z=a.at(x,y),w=.5*width*scale
    const root=[add(x-w,y,z-.004*E),add(x+w,y,z-.004*E),add(x,y,z+.014*scale)]
    const tip=add(...target,max(z+.028*scale,a.at(...target)+.006*E))
    g.f.push(s>0?[root[0],root[2],root[1]]:root.slice())
    g.center(root,tip,s<0)
    branches.push({index:i,kind:'skin',rings:[root],end:tip})
   }
  }
  const ordered=[],litFaces=new Set()
  for(let i=0;i<g.f.length;i++)if(!removed.has(i)){
   if(upper.has(i))litFaces.add(ordered.length)
   ordered.push(g.f[i])
  }
  g.f.splice(0,g.f.length,...ordered)
  g.lashUpper=litFaces
  g.lashShellCount=ordered.length-branches.filter(t=>t.kind==='skin').length*4
  return at
 }
 const earRanges={
  ears:[0,1,0],maskTop:[1.30,1.58,1.44],maskBack:[1.14,1.31,1.216],neckCut:[.55,.84,.67737],jawRise:[.035,.116,.07829],
  earLength:[.095,1.18,.214],earHeight:[.28,.82,.61],earY:[-.22,.06,-.112],
  earSweep:[-.38,.38,0],earBase:[.85,1.55,1.14],earReach:[.21,.86,.475],earPoint:[0,1,0],earTilt:[-.18,.22,0],
  earLobe:[-.08,.115,0],earRim:[.52,1.42,1],earBowl:[.012,.092,.052],
  earThickness:[.72,1.35,1],earFold:[0,.054,.028],earTrace:[0,1,0]
 }
 const earKeys=[]
 for(let i=0;i<12;i++)for(const c of ['U','V']){
  const k='aur'+i+c
  earKeys.push(k);earRanges[k]=[-1.25,1.55,0]
 }
 for(const [k,[lo,hi,val]] of Object.entries(earRanges)){
  details[k]=val;detailBounds[k]=[lo,hi]
 }
 function earShape(p){
  // A rounded upper arc, a broad outer turn, then a short fleshy lobe.
  const round=[[.006,.08],[.324,.488],[1,.128],[.765,-.252],[.32,-.496],[.044,-.305],
   [.018,.457],[.994,.559],[1.003,-.078],[.54,-.491],[.071,-.502],[.001,-.112]]
  const point=[[.005,.046],[.384,.31],[1,.394],[.687,-.064],[.243,-.465],[.03,-.34],
   [.015,.296],[.947,.425],[.998,.336],[.30,-.503],[.05,-.453],[.004,-.215]]
  return round.map((q,i)=>q.map((v,j)=>p.earTrace?p[earKeys[2*i+j]]:lerp(v,point[i][j],p.earPoint)))
 }
 function earSample(ctrl,i,t){
  const a=ctrl[i],b=ctrl[i+6],c=ctrl[(i+1)%6]
  return a.map((v,j)=>(1-t)**2*v+2*(1-t)*t*b[j]+t*t*c[j])
 }
 // Embedded patch coordinates. The origin follows the side of the skull,
 // so changing the frontal proportions does not detach the tragus.
 function earFrame(p,a){
  const raw=earShape(p)
  const ctrl=raw.map(([u,v])=>[u,v+p.earTilt*u-p.earLobe*smoother(0,-.48,v)])
  let outer=Array.from({length:36},(_,i)=>earSample(ctrl,Math.floor(i/6),i%6/6))
  // Spread the turn at the lobe over the neighboring samples. Hidden
  // lower arcs otherwise inherit a handle that reverses the rim tangent.
  if(p.earTrace){
   const source=outer
   const gap=i=>hypot(outer[i][0]-outer[i+1][0],outer[i][1]-outer[i+1][1])
   const quality=min(gap(23),gap(24))/max(1e-8,gap(23),gap(24))
   const weight=smoother(.46,.22,quality)
   for(let pass=0;pass<15;pass++){
    outer=outer.map((q,i)=>{
     if(i<=18||i>=31)return q
     const w=smoother(18,23,i)*smoother(31,25,i)
     return q.map((x,d)=>lerp(x,(outer[i-1][d]+outer[i+1][d])*.5,.62*w*weight))
    })
   }
   const low=pts=>min(...pts.map(q=>q[1]))
   const dy=low(source)-low(outer)
   for(let i=18;i<=31;i++)outer[i][1]+=dy*smoother(18,23,i)*smoother(31,26,i)
  }
  const base=new Map()
  function edge(t){
   if(!base.has(t))base.set(t,a.xyz(1,t))
   return base.get(t)
  }
  const run=p.earReach*(.55+.32*p.earPoint),length=hypot(p.earLength,run)
  const pivot=edge(p.earY)
  function project(u,v,n=0){
   const t=p.earY+p.earHeight*v,[x,y,z]=edge(t)
   // Follow the face at the root. Reduce the jaw taper toward the free
   // border, keeping the mapping affine in u for both fitting views.
   const round=1-p.earPoint
   const bend=(d,a,b)=>d/(1+(d/(d<0?a:b))**4)**.25
   const dx=bend((pivot[0]-x)*1.25,.30*p.earLength,.69*p.earLength)

   // Sink the medial edge into the cheek between the helix and lobe.
   const inset=.020*round*gauss(v,.36)
   return [x+.032-inset+(p.earLength+dx*round+inset)*u+n*run/length,y,-p.earBase-run*u*(1+p.earSweep*Math.tanh(v*2.4))+n*p.earLength/length]
  }
  return {outer,ctrl,project,edge}
 }
 // Follow high attachments without changing valence, the skull surface or the orbit.
 function earRow(p,t,column){
  if(!p.ears||column>=6)return t
  const lift=clamp(p.earY+.105,0,.108)*smoother(-.52,-.19,t)*smoother(.68,.09,t)
  // Distribute the temple and cheek rows around the attachment.
  const hi=clamp(p.earY+.50*p.earHeight+.048-.12-clamp(p.earY+.105,0,.108),0,.145)
  const lo=clamp(-.36-p.earY+.48*p.earHeight+.040,0,.090)
  const upper=hi*smoother(-.14,.15,t)*smoother(.74,.15,t)
  const lower=lo*smoother(-.76,-.39,t)*smoother(-.12,-.39,t)
  return t+(lift+(.56*upper-.41*lower)*(1-.88*p.earPoint))*smoother(6,0,column)
 }
 function extendSkin(g,p,palette,grid,nx,ts,south,a){
  const P=earFrame(p,a),J=6,N=J+12,last=ts.length-1,mid=[],frame={},sides={}
  // Keep a separate cheek strip in front of the socket. Match the jaw's
  // posterior edge to the bottom of the fitted helix in the side view.
  const lobe=P.outer.reduce((a,b)=>a[1]<b[1]?a:b)
  const end=-P.project(...lobe)[2]
  // Invert the lift of the posterior edge before solving for the jaw curve.
  const ordinate=clamp(-p.earY-p.earHeight*lobe[1],.19,.69)
  let level=ordinate
  for(let i=0;i<6;i++)level=ordinate+p.jawRise*smoother(.30,1,level)
  const rear=max(p.earBase+.225+p.maskBack-1.216,end+.095)
  const delta=rear-p.neckCut
  const power=clamp(Math.log((rear-end)/delta)/Math.log(level),1.04,3.65)
  const add=(q,shadow=0)=>g.add(q,mix(faceColor(q,p,palette),[.62,.243,.246],shadow))
  for(const side of [1,-1]){
   const rows=sides[side]=[]
   for(let j=-1;j<=last;j++){
    const id=j<0?south:grid(side*nx,j)
    const t=j<0?-1:earRow(p,ts[j],0)
    const [x,y,z]=g.v[id],half=abs(x)
    // Define the open mask in sagittal space, independent of the cheek's
    // lateral tangent. The chin end of the cut has a horizontal tangent
    // across x=0, then rises monotonically into the back of the temple.
    const h=max(0,t+1),rise=h<.22?h*(.46+.54*(h/.22)*(2-h/.22)):h
    const back=rear-delta*max(0,1-h)**power-.069*max(0,t/p.maskTop)**2
    const reach=back+z
    const jaw=smoother(.30,1,-t)
    const wall=smoother(-.65,-.32,t)*smoother(.87,.44,t)
    const row=rows[j]=[id]
    for(let k=1;k<=N;k++){
     if(j===-1&&side<0){row.push(mid[k]);continue}
     if(j>32&&j<44&&k>J&&k<J+6){row.push(-1);continue}
     const s=k/N
     // Keep the attachment loops on their original arc. Change spacing
     // progressively on the posterior strips to meet the cutting curve.
     const start=clamp(p.earBase+z-.10,.24*reach,.66*reach)
     const stop=start+.59*(reach-start)
     const section=k<=J?start*k/J:k<=J+6?lerp(start,stop,(k-J)/6):lerp(stop,reach,(k-J-6)/6)
     const off=lerp(reach*s,section,wall)
     const lift=(rise-h)*p.height+p.height*p.jawRise*jaw
     // Round the two upper corners without moving the ear socket.
     const corner=max(0,1-(p.maskTop-t)/.18-(1-s)*reach/.14)**2
     const cut=off-.034*corner
     // Use physical depth along each row. A smoothstep across the strip
     // turns back near its far edge and produces a hollow below the lobe.
     const u=off/reach
     const taper=(.146-.09*p.earPoint)*gauss(t+.4,.25)
     const blend=smoother(-.27,-.03,t)
     const roll=lerp(u*u,smoother(.14,.87,s),blend)
     const v=[x*(1-cut*cut*lerp(.026,.26,smoother(.45,1,-t))-taper*roll),y+lift*u**2.65-.034*corner,z-cut]
     row.push(add(v))
     if(j<0)mid[k]=row[k]
    }
    if(j<0)continue
    const b=rows[j-1]
    for(let k=0;k<N;k++){
     if(j>32&&j<=44&&k>=J&&k<J+6)continue
     const f=[b[k],b[k+1],row[k+1]]
     f.push(row[k])
     g.f.push(side>0?f:f.reverse())
    }
   }
   // One ring of 36 actual side-wall vertices. Clockwise as seen in
   // increasing posterior depth. No hidden cap or overlapping ear shell.
   let prev=[]
   for(let j=39;j<44;j++)prev.push(rows[j][J])
   for(let k=0;k<6;k++)prev.push(rows[44][k+J])
   for(let j=44;j>32;j--)prev.push(rows[j][J+6])
   for(let k=6;k>0;k--)prev.push(rows[32][k+J])
   for(let j=32;j<39;j++)prev.push(rows[j][J])
   const root=prev.slice(),sx=q=>[side*q[0],q[1],q[2]]
   const layers=[root]
   const ring=(fn,shade=0)=>{
    const row=P.outer.map(([u,v],i)=>add(sx(fn(u,v,i)),typeof shade==='function'?shade(i):shade))
    g.connect(row,prev,side>0)
    layers.push(row)
    prev=row
   }
   const cx=lerp(.39,.265,p.earPoint),cy=-.035
   // Front attachment flows from cheek to tragus. Only roll over the free rim.
   const free=u=>smoother(.022,.33,u)
   // A thick rim should not roll back into its narrow attachment.
   const scale=u=>1+(p.earThickness-1)*(p.earThickness>1?smoother(.31,.68,u):1)
   const bulk=u=>scale(u)*lerp(.75,1,smoother(.28,.44,p.earReach))*lerp(1,(.31+.50*smoother(1.03,.67,u)),p.earPoint)
   const F=(u,v,s,d)=>P.project(lerp(cx,u,s),lerp(cy,v,s),d*lerp(1,bulk(u),.45)*lerp(free(u),1,smoother(.97,.42,s)))
   for(const [f,b,r,d] of [[.16,.27,.89,-.11],[.32,.52,.89,-.11],[.49,.77,.89,-.11],[.66,1,.89,-.11],[.83,1,.955,-.039]]){
    ring((u,v,i)=>{
     const A=sx(g.v[root[i]]),B=P.project(lerp(cx,u,r),lerp(cy,v,r),d*bulk(u)*(1+.185*(1-p.earPoint)*smoother(.26,.63,u)*smoother(.43,.14,abs(v)))),H=P.project(u,v)
     const base=q=>P.edge(inverseY(q[1],p))
     const flow=(q,t,x=t)=>{
      const w=mix(A,q,t),C=base(A),D=base(q),E=base(w)
      return [E[0]+lerp(A[0]-C[0],q[0]-D[0],x),w[1],E[2]+lerp(A[2]-C[2],q[2]-D[2],t)]
     }
     const cut=smoother(.08,.42,u)
     const T=flow(H,f,f*f),U=flow(B,b,b**1.65)
     T[1]+=.5*(H[1]-A[1])*f*(1-f)*smoother(-.07,.22,v)*p.earPoint
     return mix(T,U,cut)
    },i=>.045*f*free(P.outer[i][0]))
   }
   ring((u,v)=>F(u,v,1,0),i=>.022*free(P.outer[i][0]))
   frame[side]={root,edge:prev.slice()}
   // A single rolled helix opens toward the cheek. Shape the concha
   // without a second concentric ridge. Fine cartilage is a texture detail.
   const R=p.earRim
   const depth=min(p.earBowl,.092*bulk(.55))
   const floor=-depth*lerp(.82,.57,p.earPoint)*lerp(1,bulk(.54),.40)
   const base=P.project(cx,cy,floor)
   const sideAxis=P.project(cx+1,cy,floor)
   const up=P.project(cx,cy+.08,floor),down=P.project(cx,cy-.08,floor)
   const normal=P.project(cx,cy,floor+1)
   const cup=(u,v,t)=>{
    const lobe=smoother(-.16,-.44,v)
    const top=smoother(.01,.37,v)
    const root=smoother(.49,.07,u)*gauss(v,.335)
    const lip=lerp(.045,.029,p.earPoint)+.004*top+.009*lobe
    const roll=(lip+.32*(p.earFold-.028))*(1-root)
    // Leave room for the first inner loop at a re-entrant root.
    const width=(.315+.075*lobe+.018*top)*lerp(R,max(R,.98),root)
    const radius=t<=1?1-width*t:(1-width)*(2-t)
    const hollow=depth*(1-.38*p.earPoint)*(1-.52*lobe)
    const d=t<=1?roll*sin(PI*t*.92)-hollow*.48*smoother(.55,1.35,t):
     roll*.249*smoother(1.35,1,t)-hollow*(.48*smoother(.55,1.35,t)+.37*smoother(1,1.84,t))
    // Open the C toward the face. There is no ridge at the medial edge:
    // one gently sinking ramp runs from the cheek to the bowl floor.
    const x=lerp(cx,u,radius),y=lerp(cy,v,radius)
    const q=F(u,v,radius,d)
    const ramp=P.project(x,y,floor*(1-radius**1.45))
    const open=mix(q,ramp,root)
    // All spokes land on one shallow paraboloid with a common tangent.
    const du=x-cx,dv=y-cy
    const bowl=base.map((b,k)=>b+du*(sideAxis[k]-b)+dv*(up[k]-down[k])/.16
      -floor*(2.15*du*du+2.85*dv*dv)*(normal[k]-b))
    return mix(open,bowl,smoother(.74,.27,radius))
   }
   for(const t of [.09,.28,.50,.72,.94,1.13,1.35,1.58,1.79]){
    ring((u,v)=>cup(u,v,t),i=>.012+.30*smoother(.55,1.62,t)*lerp(.65,1,smoother(-.38,.08,P.outer[i][1])))
   }
   g.center(prev,add(sx(cup(cx,cy,2)),.31),side>0)
   // Fair the side-wall patch with the fitted crest and cheek fixed.
   const weight=new Map(),adj=new Map()
   for(let k=0;k<layers.length;k++)layers[k].forEach((id)=>{
    const w=[.48,.74,.78,.68,.39,.078,0,.048,.035,.05,.055,.05,.055,.06,.07,.07][k]
    const anchored=k>=7&&k<=9?smoother(.235,.09,P.outer[id-layers[k][0]][0]):0
    weight.set(id,w*(1-.89*anchored))
   })
   for(let j=21;j<=46;j++)for(let k=1;k<N;k++){
    const id=rows[j][k]
    if(id>=0&&!weight.has(id))weight.set(id,j>=28&&k>=J-1&&k<=J+6?.14:0)
   }
   for(const id of weight.keys())adj.set(id,new Set())
   for(let i=g.f.length-1;i>=0;i--){
    const face=g.f[i]
    for(let j=0;j<face.length;j++){
     const id=face[j],next=face[(j+1)%face.length]
     adj.get(id)?.add(next);adj.get(next)?.add(id)
    }
   }
   for(let pass=0;pass<10;pass++){
    const next=[]
    for(const [id,w] of weight){
     const neighbors=adj.get(id),q=[0,0,0]
     for(const k of neighbors)for(let l=0;l<3;l++)q[l]+=g.v[k][l]/neighbors.size
     next.push([id,mix(g.v[id],q,w)])
    }
    for(const [id,q] of next)g.v[id]=q
   }
   // The medial arc is a landmark inside the skin, not a second helix.
   // Bridge across the fitted line with a smooth tangent from cheek to bowl.
   for(let i=-8;i<=4;i++){
    const index=(36+i)%36
    const strength=smoother(-8,-5.8,i)*smoother(5,1,i)
    if(!strength)continue
    const ids=layers.map(row=>row[index])
    const V=ids.map(id=>g.v[id]),S=[0]
    for(let k=1;k<V.length;k++)S.push(S[k-1]+hypot(...V[k].map((x,d)=>x-V[k-1][d])))
    const cheek=g.v[rows[39+i][J-1]]
    const run=hypot(...cheek.map((x,d)=>x-V[0][d]))
    const L=S[14]+run,anchor=(S[6]+run)/L
    if(anchor<.035||anchor>.965||S[15]-S[14]<1e-7||run<1e-7)continue
    const d0=V[0].map((x,k)=>(x-cheek[k])/run),d1=V[15].map((x,k)=>(x-V[14][k])/(S[15]-S[14]))
    const bridge=t=>cheek.map((x,d)=>lerp(x,V[14][d],t*t*(3-2*t))+L*t*(1-t)*((1-t)*d0[d]-t*d1[d]))
    const pin=bridge(anchor)
    // Clamped cubic spline through the fitting landmark, C2 at the join.
    const rate=1.5*(1-2*anchor)/(anchor*(1-anchor))
    for(let k=0;k<14;k++){
     if(k===6)continue
     const t=(S[k]+run)/L,r=t<anchor?t/anchor:(1-t)/(1-anchor)
     const w=r*r*(3-2*r+(r-1)*rate*(t<anchor?anchor:anchor-1))
     const target=bridge(t).map((x,d)=>x+w*(V[6][d]-pin[d]))
     g.v[ids[k]]=mix(V[k],target,strength*lerp(1,.72,p.earPoint))
    }
   }


   // Blend the ends of the attachment in both mesh directions. Relax
   // through the rim, then distribute each fitting correction over the
   // adjoining rings to avoid a crease where the free edge starts.
   const band=layers.map((row,k)=>row.map((id,i)=>{
    const fade=gauss(i-4,2.65)+gauss(i-28.5,2.55)
    return fade*smoother(15,9,k)*smoother(-1,2,k)
   }))
   const pin=layers[6].map(id=>g.v[id])
   for(let iteration=0;iteration<13;iteration++){
    const changed=[]
    for(let k=0;k<15;k++)for(let i=0;i<36;i++){
     const w=band[k][i]
     if(w<.003)continue
     const id=layers[k][i],near=adj.get(id),avg=[0,0,0]
     for(const n of near)for(let d=0;d<3;d++)avg[d]+=g.v[n][d]/near.size
     changed.push([id,mix(g.v[id],avg,.68*w)])
    }
    for(const [id,q] of changed)g.v[id]=q
   }
   for(let i=0;i<36;i++){
    const delta=pin[i].map((x,d)=>x-g.v[layers[6][i]][d])
    for(let k=0;k<15;k++){
     const id=layers[k][i],weight=k<6?smooth(-1,6,k):smooth(15,6,k)
     g.v[id]=k===6?pin[i]:g.v[id].map((x,d)=>x+delta[d]*weight)
     if(k<6)g.v[id][1]+=lerp(.018,.033,smoother(.22,.31,p.earReach))*min(1,p.height)*gauss(i-5.45,1.95)*sin(PI*k/6)*smoother(0,4,k)*(1-p.earPoint)
    }
   }
   // Fair the lobe together with the adjacent jaw strip. Return each fitting
   // displacement over consecutive rings to avoid folding the back wall.
   const lowerPatch=new Map()
   for(let j=21;j<39;j++)for(let k=1;k<N;k++){
    const id=rows[j][k]
    if(id>=0)lowerPatch.set(id,.7*smoother(21,31,j)*smoother(39,33,j)*smoother(1,6,k)*smoother(N,13,k))
   }
   for(let k=0;k<=13;k++)for(let i=16;i<=34;i++){
    
    const w=smoother(16,22,i)*smoother(32,27,i)*smoother(13,8,k)
    lowerPatch.set(layers[k][i],.79*w)
   }
   for(let pass=0;pass<13;pass++){
    const next=[]
    for(const [id,w] of lowerPatch){
     if(w<.001)continue
     const around=adj.get(id),v=[0,0,0]
     for(const n of around)for(let d=0;d<3;d++)v[d]+=g.v[n][d]/around.size
     next.push([id,mix(g.v[id],v,w)])
    }
    for(const [id,v] of next)g.v[id]=v
    for(let i=17;i<34;i++){
     const delta=pin[i].map((x,d)=>x-g.v[layers[6][i]][d])
     for(let k=0;k<=13;k++){
      const id=layers[k][i],a=smoother(k<6?8:8.45-2*p.earPoint,0,abs(k-6))
      g.v[id]=k===6?pin[i]:g.v[id].map((x,d)=>x+a*delta[d])
     }
    }
   }
   // Fair both sides of the medial seam through its pinned point. Blend
   // the slope over several loops instead of averaging vertex normals.
   for(let i=-8;i<=5;i++){
    const n=(36+i)%36,blend=smoother(-8,-5.5,i)*smoother(5,1,i)
    const V=layers.map(row=>g.v[row[n]])
    const distance=(a,b)=>hypot(...a.map((x,d)=>x-b[d]))
    const L=distance(V[2],V[6]),R=distance(V[10],V[6])
    if(min(L,R)<1e-6)continue
    const tangent=V[6].map((x,d)=>((x-V[2][d])/L+(V[10][d]-x)/R)*.5)
    for(const step of [-1,1]){
     const span=step<0?L:R
     for(let k=1;k<=3;k++){
      const j=6+k*step,t=k/4,w=min(1,blend*(1-t*t*t)*lerp(1.065,.93,smoother(-5,-8,i)))
      const line=V[6].map((x,d)=>x+t*step*span*tangent[d])
      g.v[layers[j][n]]=mix(V[j],line,w)
     }
    }
   }
  }
  g.ears=frame
  const right=sides[1],left=sides[-1]
  const flank=rows=>rows.map(row=>row[N])
  const top=[...right[last].slice(1).reverse(),...seq(2*nx+1,i=>grid(nx-i,last)),...left[last].slice(1)]
  const boundary=[right[-1][N],...flank(right).slice(0,-1),...top,...flank(left).slice(0,-1).reverse(),left[-1][N]]
  g.maskBoundary=boundary
  g.outline=boundary.map(k=>g.v[k])
 }



 function limit(o={}){
  const p={}
  for(const k in base)p[k]=clamp(Number.isFinite(o[k])?o[k]:base[k],...bounds[k])
  {
   for(const k in details)p[k]=clamp(Number.isFinite(o[k])?o[k]:details[k],...detailBounds[k])
  }
  p.lashPreset=Math.round(p.lashPreset)
  // Older files may omit this field or request flat ribbons. All meshes
  // use either volumetric sections or the selected bilateral preset.
  p.lashSolid=1
  if(Number.isFinite(o.lowerInkSpan)&&!Number.isFinite(o.lowerWidth)){
   if(!p.lowerInkSpan)p.lowerWidth=0
   else{
    if(!Number.isFinite(o.lowerFrom))p.lowerFrom=1-p.lowerInkSpan
    if(!Number.isFinite(o.lowerTo))p.lowerTo=1
   }
  }
  p.ears=p.ears>=.5?1:0
  if(!p.ears)delete p.earTrace
  if(p.earTrace!==1||!earKeys.every(k=>Number.isFinite(o[k]))){
   delete p.earTrace;for(const k of earKeys)delete p[k]
  }
  if(!p.ears)for(const k in earRanges)delete p[k]
  if(p.lipTrace!==1||!(p.lipPt3X>p.lipPt0X)){for(const k of lipKeys)delete p[k];p.mouthGap=min(p.mouthGap,.285)}
  for(const k in opticalControls)if(!p[k])delete p[k]
  if(!p.hiddenFore)delete p.hiddenFore
  if(!p.hiddenRoot){delete p.hiddenRoot;delete p.rootReach}
  if(!p.cheekPad)delete p.cheekPad
  if(!p.cornerDepth)delete p.cornerDepth
  else p.cornerDepth=min(p.cornerDepth,cornerLimit(p))
  for(const k of profileKeys)if(!p[k])delete p[k]
  for(const k of ['pupilWidth','pupilTaper'])if(!Object.hasOwn(o,k))delete p[k]
  if(!Object.hasOwn(o,'nostrilShade'))delete p.nostrilShade
  if(!Object.hasOwn(o,'chinRound'))delete p.chinRound
  if(!Object.hasOwn(o,'lashFan'))delete p.lashFan
  if(!Object.hasOwn(o,'profileArc'))delete p.profileArc
  p.sharpen=min(p.sharpen,(p.lashWrap>0?.50:.605)-abs(p.arch))
  p.eyeW=min(p.eyeW,2*(.914-p.eyeX),2*(p.eyeX-.175))
  p.eyeH=min(p.eyeH,1.35*p.eyeW,.581*p.height)
  p.corner=clamp(p.corner,-min(.395*p.eyeH,.215*p.eyeW),min(.39*p.eyeH,.215*p.eyeW))
  p.slant=clamp(p.slant,-min(.532*p.eyeW,1.54*p.eyeH),min(.532*p.eyeW,1.54*p.eyeH))
  fitEnvelope(p)
  keepLidsValid(p)
  p.irisW=min(p.irisW,.923*p.eyeW)
  p.browY=max(p.browY,p.eyeH*.5+.063+p.lash)
  p.mouthAt=max(p.mouthAt,p.noseAt+max(.19,.208/p.height))
  if(p.browBulk>0){
   const arm=.5*p.browSpan
   const w=.977*width(inverseY(p.browY+p.browBulk+.06,p),p)
   p.browOffset=clamp(p.browOffset,arm+.027-p.eyeX,w-arm-p.eyeX)
  }
  if(p.lipTrace)constrainTrace(p);else constrainMouth(p)
  p.irisDX=clamp(p.irisDX,-p.eyeW*.206,p.eyeW*.165)
  p.irisDY=clamp(p.irisDY,-.40*p.eyeH,.495*p.eyeH)
  return p
 }
 const eyeKeys=[...Object.keys(lashRanges),'eyeX','eyeW','eyeH','slant','corner','blink','arch','sharpen','browY','browTilt','browArch','lash','inkOuter','wingW','wingY','wingSplit','socket','orbitZ','orbitTurn','lidAngle','irisW','aspect','irisDX','irisDY','yawI','leanI','bowl','ratio','inset','basin','pupil','arcMix','arcSoft',...arcKeys]
 // Apply a dimensionless outline at a chosen face scale.
 function eyeStyle(source,style,holdSize=false){
  const p=limit(source),r=limit(style)
  const z={...p,...style}
  if(holdSize){
   const w=p.eyeW/r.eyeW,h=p.eyeH/r.eyeH
   for(const k of ['eyeW','irisW','irisDX'])z[k]=r[k]*w
   for(const k of ['eyeH','slant','corner','irisDY','wingY'])z[k]=r[k]*h
   z.aspect=r.aspect*h/w
  }
  return z
 }
 // Approximate the inactive ellipse with three quadratic arcs per lid.
 // Coefficients minimize vertical drift on the same angular grid as lids(),
 // including filtering, mirroring and the center-height constraint.
 function editorBase(p){
  if(p.arcMix>0)return p
  const z={...p,arcMix:1,arcSoft:1}
  const profile={X1:.21956,X2:.78044,H1:.433,H2:.433,T1:.012,T2:.5,T3:.988,B1:.263775,B2:.60762,B3:.263775}
  for(const side of ['up','lo'])for(const k in profile)z[side+k]=profile[k]
  return z
 }
 // The weight of the secondary outline must vanish with its influence.
 // Otherwise unused controls on an ellipse affect a blend with traced lids.
 function blendForm(a,b,amount){
  const t=Number.isFinite(amount)?clamp(amount,0,1):0
  const x=limit(a),y=limit(b)
  if(t===0)return x
  if(t===1)return y
  const q={}
  for(const k in base)q[k]=lerp(x[k],y[k],t)
  if('mouthGap' in x||'mouthGap' in y)for(const k in details)q[k]=lerp(x[k]??details[k],y[k]??details[k],t)
  if(!('profileArc' in x||'profileArc' in y))delete q.profileArc
  // A style ID is categorical. Never blend through unrelated IDs.
  if(x.lashPreset||y.lashPreset)q.lashPreset=x.lashPreset===y.lashPreset?x.lashPreset:0
  if(x.lipTrace&&y.lipTrace){q.lipTrace=1}else for(const k of lipKeys)delete q[k]
  const w=q.arcMix>0?t*y.arcMix/q.arcMix:t
  for(const k of ['arcSoft',...arcKeys])q[k]=lerp(x[k],y[k],w)
  return limit(q)
 }
 // Uniform zoom preserves the relative eye, iris and canthus placement.
 // A surrounding cheek can set a tighter bound than the scalar slider range.
 function resizeEyes(source,requestedWidth){
  const raw=limit(source)
  const keys=['eyeW','eyeH','corner','slant','irisW','irisDX','irisDY','lash','wingY']
  const target=Number.isFinite(requestedWidth)?requestedWidth:raw.eyeW
  const requested=target/raw.eyeW
  let factor=requested
  for(const k of keys){
   if(abs(raw[k])<1e-12)continue
   const [a,b]=bounds[k].map(v=>v/raw[k])
   factor=clamp(factor,min(a,b),max(a,b))
  }
  const sample=f=>{
   const z={...raw}
   for(const k of keys)z[k]=raw[k]*f
   const q=limit(z)
   if(abs(q.arcMix-z.arcMix)>1.e-7||keys.some(k=>abs(q[k]-z[k])>1e-7))return null
   return q
  }
  let p=sample(factor)
  if(!p){
   p=raw
   let feasible=1,blocked=factor
   for(let n=0;n<11;n++){
    const u=(feasible+blocked)/2,z=sample(u)
    if(z){p=z;feasible=u}else blocked=u
   }
  }
  return {p,limited:abs(p.eyeW-target)>.00005,scale:p.eyeW/raw.eyeW}
 }
 function basis(kn,x){
  let i=3,n=kn.length-4
  x=clamp(x,kn[3],kn[n]);while(i<n-1&&x>=kn[i+1])i++
  const b=[1,0,0,0]
  for(let k=1;k<=3;k++){
   let last=0
   for(let l=0;l<k;l++){
    const high=kn[i+l+1],low=kn[i+l+1-k],s=b[l]/(high-low)
    b[l]=last+(high-x)*s
    last=(x-low)*s
   }
   b[k]=last
  }
  return [i-3,b]
 }
 function field(u,t){
  const [i,b]=basis(prior.s,2/PI*Math.asin(clamp(abs(u),0,1))),[j,g]=basis(prior.t,t)
  let z=0
  for(let r=0;r<4;r++){
   const f=prior.z[j+r]
   z+=g[r]*(f[i]*b[0]+f[i+1]*b[1]+f[i+2]*b[2]+f[i+3]*b[3])
  }
  return z
 }
 const crown=1.76
 function width(t,p){
  if(t<0){
   const d=-t
   const w=1-p.taper*d-.046*d*d-(.954-p.taper)*pow(d,p.jaw)+p.chinEase*25.81175*pow(d,9)*(1-d)
   const wa=(p.jawArc||0)*gauss(d-.81,.092)*smoother(1,.891,d)+(p.faceArc||0)*gauss(d-.38,.171)*smoother(0,.22,d)
   // Round the polar cap with a square-root onset, then fade into the jaw.
   const cap=(p.chinRound||0)*min(1.68,.073*p.jaw*p.jaw)*pow(d,14)
   return sqrt(max(0,w*w+(.12*smooth(.944,1,d)+cap)*(1-d)))+wa
  }
  const a=p.taper**2-.092
  const w=sqrt(max(0,1+2*p.taper*t+a*t*t-(1+2*p.taper*crown+a*crown*crown)*(t/crown)**3))
  return w*(1+(p.temple-1)*smooth(0,.92,t))
 }
 function ordinate(t,p){return t*(p.height+(1-p.height)*smooth(0,.87,t))}
 function inverseY(y,p){
  if(y<=0)return y/p.height
  if(y>=.87)return y
  let t=y
  for(let k=0;k<5;k++) t=y/(p.height+(1-p.height)*smooth(0,.87,t))
  return t
 }
 // The nasal root belongs to the fixed forehead. Find its stationary point
 // once per prior so the dorsal curve can meet it with a horizontal Z tangent.
 const rootD=(()=>{
  let lo=0,hi=.073
  for(let i=0;i<23;i++){
   const d=.5*(lo+hi)
   if(field(0,-d-.00001)>field(0,-d+.00001))hi=d
   else lo=d
  }
  return .5*(lo+hi)
 })()
 const rootZ=field(0,-rootD)
 const rootK=(field(0,-rootD-.0003)+field(0,-rootD+.0003)-2*rootZ)/9e-8
 const smoother=(a,b,x)=>{const t=clamp((x-a)/(b-a),0,1);return t*t*t*(10+t*(-15+6*t))}
 const noseExponent=n=>7+8*smoother(.16,.405,n)
 function nasalCurve(p){
  const n=p.noseAt,H=n-rootD,T=p.nose-rootZ
  const k=noseExponent(n)
  const A=k/(k+2),B=k/(k+4)
  const a=clamp(rootK*H*H*B/max(.0001,2*T-rootK*H*H*(A-B)),.10,.55)
  // Integral of (2aq + 4(1-a)q^3)(1-q^k). Positive strictly between
  // the root and tip at ANY projection. One continuous turn at the tip.
  const C=q=>q*q*(a+(1-a)*q*q-q**k*(2*a/(2+k)+4*(1-a)*q*q/(4+k)))
  const norm=T/C(1)
  // A small monotone reparametrization follows the median shoulder at
  // normal projection. It vanishes at low projection. The shift and its
  // first derivative vanish at both ends, preserving the turn at the tip.
  const delay=4.6*smoother(.115,.228,p.nose)
  // Rounding at the tip is shared by both arcs. Their values, tangents
  // and second derivatives agree at the maximum, including on short noses.
  const curvature=norm*k*(4-2*a)/(H*H)
  const k0=.34,end=.078,span=.85*.355
  const eps=2*k0/(curvature*span*span/(p.nose-end)-6)
  return (d,v,old)=>{
   if(d<n){
    const u=(d-rootD)/H
    // Monotone retiming preserves both endpoint slopes at low projection.
    const q=u+.134*Math.tanh((p.bridgeBend||0)/.024)*(4*u*(1-u))**2
    return rootZ+norm*C(q-delay*q**9*(1-q)**2)
   }
   const t=min(1,max(0,v/.85)),g=t*t*(3-2*t+k0*(1-t)**2/(t+eps))
   const z=lerp(p.nose,end,g)
   return lerp(z,old,smoother(.625,.904,v))
  }
 }
 function surface(p){
  if(p.foreSet===undefined||p.mouthGap===undefined)p={...details,...p}
  const localBasis=profileKeys.some(k=>p[k])?profileBasis(p):null
  const dorsal=nasalCurve(p)
  // Build the rounded volume separately from the sharper fitted average.
  // Orthographic landmarks, width and height stay common to both. All
  // distances here are relative to the face; nothing uses a painted mask.
  const arcMix=p.profileArc||0
  const soft=p.cheekSoft||0
  const roundedMix=lerp(smoother(0,1,soft),1,.81*arcMix)
  const n=p.noseAt,h=p.height
  const high=.086,depth=p.nose-high,doming=.125
  const chinPower=5.6+2.78*smoother(4,7.42,p.jaw)
  const drop=high+.218-doming*(1-n)**2
  const sx=(.050+.100*(depth-.030))*p.bridge**.81
  const sy=(.051+.237*(depth-.030))/Math.sqrt(h)
  // A sagittal guide for a rounded brow, a recessed root and a long
  // under-nose arc. The cheek carrier and the crest have their own
  // curvatures. They meet with a horizontal tangent at both extrema.
  function archedSections(){
   const root=-.042,floor=.013,H=n-root,tail=1-n,M=p.nose-floor
   const mouth=clamp(-upperY(p)/p.height,n+.15,.82)
   const memo=new Map()
   function cubic(u,a,b,va,vb){
    return lerp(a,b,u*u*(3-2*u))+u*(1-u)*((1-u)*va-u*vb)
   }
   return d=>{
    if(memo.has(d))return memo.get(d)
    let z,cap
    if(d<root){
     const v=clamp((root-d)/(crown+root),0,1),w=1-v
     const globe=(1-sqrt(1-v**2.5))*(1+.453*w+.163*w*w)
     z=cap=floor+.151*(1-exp(-((v/.215)**2.18)))-(.151+floor+.86)*globe
    }else{
     const q=(d-root)/H
     const h=clamp((d-n)/(mouth-n),0,1),b=clamp((d-mouth-max(0,p.mouthGap-.009)/p.height)/max(.05,1-mouth-max(0,p.mouthGap-.009)/p.height),0,1)
     const depth=.006+.163*M
     if(d<n){
      const f=q**2.62
      z=floor+M*f*(1+2.62/67*(1-q**67))
     }else if(d<mouth){
      const base=p.nose-M*.43,tip=base-.172*M
      if(h<.36){
       const t=h/.36
       z=p.nose-(p.nose-base)*t*t*(1.31-.31*t)
      }else if(h<.834){
       const t=(h-.36)/.474
       z=base+M*(-.195*(1-exp(-4.9*t))+.02155*t**4)
      }else{
       const t=(h-.834)/.166
       z=lerp(tip,depth-.005,t*(.245+.755*t))
      }
     }else{
      if(b<.157){
       const t=b/.157
       z=cubic(t,depth-.005,depth-.024,.022,-.059)
      }
      else if(b<.69)z=cubic((b-.157)/.533,depth-.024,-.076,-.200,-.060)
      else {
       const r=(b-.69)/.31
       z=-.076-.035*r-.107*(1-sqrt(max(0,1-r**4.25)))
      }
     }
     // Carry the small lip arcs on the midline. Their depth decays
     // before the corners, leaving the cheek plane uninterrupted.
     const rise=.36*M*(1-exp(-1.87*q**2.37))
     const top=floor+rise
     const t=(d-mouth)/(1-mouth),lower=.010-.129*t+.014*t*t
     const base=lerp(top,lower,smoother(-.024,1.216,(d-n)/(mouth-n)))
     const delta=z-base,s=.015
     const relief=.5*(delta+hypot(delta,s))*smoother(.88,.18,b)*smoother(0,.65,q)
     cap=z-relief
    }
    const ans=[cap,z-cap]
    if(memo.size<2800)memo.set(d,ans)
    return ans
   }
  }
  const arches=arcMix?archedSections():null

  const cheekRadius=.538
  const cheekAxis=(u,r)=>{const q=(u/r)**2;return q*q*exp(2*(1-q))}
  // A single convex skin section, then a small radial tip. The nasal
  // return has one tangent plane at its peak and approaches the unbroken
  // surface everywhere, rather than carrying a kink into the cheeks.
  function roundVolume(a,d,sectionOnly=false){
   const q=d-n,down=max(0,q/(1-n))
   let cap=high-doming*q*q-drop*(1-sqrt(max(0,1-down**chinPower)))+.100*smoother(.01,-.62,d)
   const alt=arches?arches(d):null
   if(alt)cap=lerp(cap,alt[0],arcMix)
   const arc=sqrt(max(0,1-a*a))
   const remaining=max(0,1-(d+hypot(d,.092))/(1+hypot(1,.092)))
   const lowEdge=-.218-.461*sqrt(remaining)-.19*remaining
   const edge=lerp(lowEdge,-.86,arcMix*smoother(.061,0,d))
   const widthZ=cap-edge
   // The lip opening is close to planar in the broad, padded face.
   // Sweep its support into the cheeks over a wider arc. This keeps the
   // return small at a nearly horizontal upper lip in a true side view.
   const smileBase=.314*smoother(.122,.415,p.mouth)*gauss(d-p.mouthAt-.053,lerp(.183,.126,arcMix))
   const flat=arcMix*smoother(.22,.498,d)
   const wide=smileBase*(1+.003*flat)*exp(-.53*(a/(.406+.056*flat))**4)
   // Keep the upper lip broad only within the oral region. Away from
   // the mouth blend back to the continuous malar envelope.
   const setback=arcMix*.602*(p.nose-.026)*smoother(.16,.71,a)*gauss(d-.514,.157)*smoother(.974,.749,d)
   const lateral=widthZ*(1-arc*(1+(.162+wide)*a*a))+arc*setback
   const r=(a/sx)**2+(q/sy)**2
   let tip=depth*(1+r*.243)**(-2.20)*smoother(.555,.31,a)*smoother(-.18,.025,d)*smoother(n+.47,n+.20,d)
   if(alt){
    const width=(.158+.048*smoother(n-.052,n+.188,d))*p.bridge**.71
    tip=lerp(tip,alt[1]*gauss(a,width)*smoother(.695,.49,a),arcMix)
   }
   // Express the broad cheek lift as a fraction of the available
   // cross-sectional depth. A short or almost flat muzzle cannot
   // acquire two secondary peaks from a positive cheek setting.
   const qx=(a/cheekRadius)**2
   const malar=qx*exp(2*(1-qx))*gauss(d-p.cheekY,.217)*smoother(1,.78,a)
   const loss=lateral*(1-p.cheek*6.73*malar)
   return sectionOnly?loss:cap+tip-loss
  }
  const roundedAt=t=>roundedMix*lerp(smoother(.635,.15,t),1,arcMix)
  function unmoved(u,t) {
   const blend=roundedAt(t)
   if(blend===0)return classic(u,t)
   const z=roundVolume(abs(u),-t)
   if(blend===1)return z
   return lerp(classic(u,t),z,blend)
  }
  function classic(u,t) {
   let w=width(t,p),a=abs(u),x=a*w
   let nt=t+(p.noseAt-.28)*lerp(smooth(-rootD,-p.noseAt,t),smooth(.01,-p.noseAt,t),smoother(.14,.32,a))*smooth(-p.mouthAt,-p.noseAt,t)
    +(p.mouthAt-.635)*smooth(-p.noseAt,-p.mouthAt,t)*smooth(-.982,-p.mouthAt,t)
   const nasalt=nt
   nt+=(p.cheekY-.395)*smooth(-.16,-p.cheekY,t)*smooth(-.713,-p.cheekY,t)*smooth(.115,.423,x)*smooth(.958,.734,a)
   let nose=smooth(-.02,-.205,nt)*smooth(-.61,-.38,nt)
   const stretch=r=>1+(1/p.bridge-1)*gauss(r*w,.151)*nose
   let z=field(a*stretch(a),nt)
   if(nt<-.635&&a<.255){
    const root=field(0,nt),D=field(.255,nt)-root,G=(field(.256,nt)-field(.254,nt))*127.5
    const q2=(a/.255)**2
    z=lerp(z,root+q2*((2*D-.5*G)+q2*(.5*G-D)),smooth(-.635,-.761,nt))
   }
   if(-t>rootD&&nasalt>-.601&&a<.32){
    // Transfer projection through the curved cross-section. Integrating
    // a tapered weight over relative depth gives a smooth fade.
    const v=(-nasalt-.28)/.355,mid=field(0,nasalt),edge=field(.32*stretch(.32),nasalt)
    const target=dorsal(-t,v,mid)
    const r=clamp((mid-z)/max(.0001,mid-edge),0,1)
    const s=max(0,(r-.55)/.45)
    const fall=(.775-r+.45*s*s*s*(1-.5*s))/.775
    z+=(target-mid)*fall*smoother(.32,.265,a)
   }
   z+=p.cheek*gauss(x-.51,.202)*gauss(t+p.cheekY,.131)*smooth(.99,.79,a)*smooth(.08,.24,x)
   // Broad temple band is held independent of the orbit.
   const lateral=pow(clamp(1-Math.acos(clamp(a,0,1))/.69,0,1),3)
   const side=-.86+.297*(sqrt((t+.02)**2+.078**2)-t-.02)
   const arc=sqrt(max(0,1-a*a))
   if(lateral>0)z+=lateral*(side-field(1,nt))
   const vault=-.86+w*(.856+.175*a*a)*arc
   z=lerp(z,vault,smooth(.29,.966,t))
   z=lerp(z,-.266+.065*sqrt(max(0,1-a*a))*sqrt(max(0,1+t)/.06),smooth(-.916,-1,t))
   return z
  }
  // Signed displacement is localized in front of the temporal band.
  const orbital=(x,y)=>smooth(.10,.36,x)*smooth(.945,.656,x)*gauss(y,.198)
  const {eyeX,eyeW,eyeH,slant,arch,sharpen}=p
  const ix=eyeX+p.irisDX,iy=p.irisDY
  const {rim}=lids(p)
  const openings=[rim(2*p.irisDX/eyeW,1,0),rim(2*p.irisDX/eyeW,-1,0)]
  const unstretched=(x,y)=>{const t=inverseY(y,p);return unmoved(x/width(t,p),t)}
  const zA=unstretched(ix,.35),zB=unstretched(ix,-.30)
  const mid=.5*(openings[0][1]+openings[1][1])
  const ref=lerp(zB,zA,(mid+.30)/.65)
  const unconstrained=.5*(unstretched(...openings[0])+unstretched(...openings[1]))
  const weight=.5*(orbital(...openings[0])+orbital(...openings[1]))-lerp(orbital(ix,-.30),orbital(ix,.35),(mid+.30)/.65)
  const [yu,yd]=openings.map(k=>k[1])
  const desired=(yu-yd)*tan(p.lidAngle*rad)
  const db=orbital(ix,yu)-orbital(ix,yd)
  const tiltWeight=(x,y)=>orbital(x,y)*y*smooth(.312,.17,abs(y))*gauss(x-ix,.147)
  const dt=tiltWeight(ix,yu)-tiltWeight(ix,yd)
  const avgT=(tiltWeight(ix,yu)+tiltWeight(ix,yd))*.5
  const errMean=ref-unconstrained-p.socket
  const errTilt=desired-unstretched(ix,yu)+unstretched(ix,yd)
  const denom=max(.023,weight*dt-db*avgT)
  // Large apertures can exhaust the linear solve. Ease the depth on
  // soft cheeks to keep depth and tilt controls responsive at the limit.
  const tiltRaw=(errTilt*weight-errMean*db)/denom
  const tilt=lerp(clamp(tiltRaw,-.205,.304),.389*Math.tanh(tiltRaw/.398),soft)
  const liftRaw=(errMean-tilt*avgT)/max(.185,weight)
  const lift=lerp(clamp(liftRaw,-.10,.105),.174*Math.tanh(liftRaw/.174),soft)
  function support(u,t){
   const x=abs(u*width(t,p)),y=ordinate(t,p)
   let z=unmoved(u,t)
   let offset=(lift*(1-.584*(p.cheekSoft||0))*orbital(x,y)+tilt*tiltWeight(x,y))*smooth(.991,.844,abs(u))
   // Sweep the canthi back independently of iris yaw. The orbit ends before
   // the temple so socket depth cannot introduce a lateral silhouette dent.
   const sweep=(x-eyeX)/max(.235,.5*eyeW)
   offset+=(p.orbitZ-p.orbitTurn*sweep)*smoother(.075,.269,x)*smoother(.986,.794,x)*smoother(.49,.212,abs(y))*smoother(.989,.858,abs(u))
   const softBlend=roundedAt(t)
   if(softBlend>0){
    // A broad, even socket. Feather both canthi into the same cheek
    // and retain a zero first derivative at the bridge and at the temple.
    const angle=abs(u),c=.54+.52*(eyeX-.54),q=(angle/c)**2
    const one=q*exp(1-q)*smoother(1,.758,angle)
    const d=-t,sy=.204+.108*eyeH
    const bed=gauss(y,sy)
    const roll=Math.tanh((x-eyeX)/(.25+.18*eyeW))
    let approach=(.216*lift+.65*tilt*y+.71*p.orbitZ-.73*p.orbitTurn*roll)*bed*one
    // A continuous orbital sweep keeps the canthus behind the root in
    // profile. It is independent of the iris shape and fades to zero
    // before the temples, the nose tip and the polar cap.
    if(arcMix)approach-=arcMix*.063*(1-gauss(angle,.203))*smoother(.98,.68,angle)*gauss(y-.038,.274)*smoother(1.21,.77,t)*smoother(.541,.211,d)
    // Keep orbital depth in the socket. Carrying its offset down into
    // a wide, open upper lip would cut a step in the side silhouette.
    if(arcMix)approach*=1-arcMix*smoother(.235,.593,d)*smoother(.595,.224,angle)
    if(approach>0){
     // Measure clearance to the broad shell only. Counting the projecting
     // tip as additional clearance raises a second ridge at its flanks.
     const space=.59*roundVolume(angle,d,true)
     approach=space*Math.tanh(approach/max(1e-14,space))
    }
    const local=-.74*p.turn*cheekAxis(angle,.735)*gauss(d-.357,.206)*smoother(1,.819,angle)*smoother(.29,.572,angle)
    offset=lerp(offset,approach+local,softBlend)
   }
   // Smoothly reserve the available room in front of the orbit.
   if(offset>0&&x<.76&&t<.4&&t>-.58){
    const room=max(0,unmoved(0,t)-z)
    if(offset>.44*room){
     const safe=room*(.44+.29*Math.tanh((offset/max(1e-14,room)-.44)/.29))
     offset=lerp(offset,safe,smoother(.76,.51,x)*smoother(.4,.235,t)*smoother(-.58,-.455,t))
    }
   }
   z+=offset
   // A separate lateral cheek correction. Hold x = 0.50 and the outer edge fixed.
   z-=(1-softBlend)*p.turn*smooth(.5,.75,x)*smooth(.998,.882,abs(u))*smooth(.17,.393,-t)*smooth(.701,.407,-t)
   return z
  }
  // Refair the preset section network when projection, length or
  // orbital displacement approach their limits. Fit in (u,t) before
  // tessellation, so face valence and the quad diagonal cannot imprint
  // a ridge. The central meridian is a boundary condition, not a sample.
  const stretchRisk=1-(1-smoother(.042,.112,abs(n-.280)))*
   (1-smoother(.046,.106,abs(p.nose-.221)))*(1-smoother(.16,.29,abs(p.height-1.05)))*
   (1-smoother(.128,.403,abs(p.bridge-1)))*(1-smoother(.024,.054,abs(p.cheek)))*
   (1-smoother(.028,.075,abs(p.orbitZ)))*(1-smoother(.17,.55,soft))
  const offsetRisk=smoother(.042,.076,max(0,p.orbitZ)+.35*max(0,p.orbitTurn))
  // Two moderate controls can add up to a high forward displacement
  // at the inner canthus. Account for their joint action before relaxing.
  const innerPull=p.orbitZ+p.orbitTurn*(eyeX-.174)/max(.235,.5*eyeW)
  const coupled=smoother(.021,.047,max(p.orbitZ,innerPull)+.21*max(0,lift))
  // Even the neutral preset surface needs continuous transverse
  // sections. Keep the rounded carrier and explicit profile independent.
  const risk=stretchRisk+(1-stretchRisk)*coupled
  const amount=(risk+(1-risk)*.987*(1-arcMix))*(1-smoother(.52+.31*offsetRisk,.94+.06*offsetRisk,soft))
  function fairPatch(wide){
   const br=p.bridge**.62
   const ku=wide?[0,0,0,0,.145,.287,.432,.578,.71,.813,.887,.95,1,1,1,1]:[0,0,0,0,.048*br,.095*br,.145*br,.208+.062*(br-1),.269,.348,.43,.526,.62,.712,.795,.86,.919,.965,1,1,1,1]
   const nu=ku.length-4,nt=87,O=-.840,step=.021
   const pos=Array.from({length:nu},(_,i)=>(ku[i+1]+ku[i+2]+ku[i+3])/3)
   const table=new Float64Array(nu*nt)
   const raw=new Float64Array(nu*nt)
   const leftmost=.005
   const reach=(.18/max(.134,n))**2*(p.nose/.279)
   const guard=(wide?.0011:.0015+.002*reach)+.006*reach*smoother(.262,.161,n)
   for(let k=0;k<nt;k++){
    const t=-(O+k*step)
    for(let i=0;i<nu;i++){
     const u=pos[i]
     raw[k*nu+i]=support(u,t)+sections(u,-t)
    }
   }
   // Prefilter along each meridian in physical units. The exposed,
   // sharp midline passes into broader flanks as radius increases.
   for(let i=2;i<nu;i++){
    const u=pos[i]
    const r=(wide?.092:.034+.052*smoother(.025,.25,u))/sqrt(h)
    const m=Math.ceil(3.4*r/step)
    const filter=Array.from({length:2*m+1},(_,j)=>gauss((j-m)*step,r))
    for(let k=0;k<nt;k++){
     let top=0,v=0
     for(let j=-m;j<=m;j++){
      const y=clamp(k+j,0,nt-1)*nu
      const b=filter[j+m]
      v+=raw[y+i]*b;top+=b
     }
     v/=top
     if(u<.54){
      const axis=raw[k*nu]
      // A smooth one-sided bound. Leave the centre proud without
      // turning the shallowest section into a flat shelf.
      const limit=i>2?table[k*nu+i-1]:axis
      const gap=.108*(u*u-(i>2?pos[i-1]**2:0))
      const threshold=min(limit-gap,axis-.118*u*u)
      const residual=v-threshold
      const fair=v-.5*(residual+hypot(residual,leftmost+.022*u))
      v=lerp(v,fair,smoother(.581,.351,u))
     }
     table[k*nu+i]=v
    }
   }
   return (u,t)=>{
    const [i,b]=basis(ku,u),y=(-t-O)/step,j=Math.floor(y),r=y-j,l=1-r
    const center=i<=8?unmoved(0,t)+sections(0,-t):0
    const b0=l*l*l/6,b1=(4-6*r*r+3*r*r*r)/6,b2=(4-6*l*l+3*l*l*l)/6,b3=r*r*r/6
    let z=0,axis=0
    for(let k=0;k<4;k++){
     const ind=k+i,off=j*nu+ind
     if(ind<2)axis+=b[k]
     else {
      let v=table[off-nu]*b0+table[off]*b1+table[off+nu]*b2+table[off+2*nu]*b3
      // A convex run-up to a tall tip can overtake the midline after
      // longitudinal filtering. Reserve the chord error of the short,
      // steep section and taper the constraint off before the canthus.
      if(ind<=8){
       const m=pos[ind],delta=v-center+.15*m*m+guard
       v-=.5*(delta+hypot(delta,guard))*smoother(.539,.307,m)
      }
      z+=b[k]*v
     }
    }
    if(axis>0)z+=axis*center
    return z
   }
  }
  // Depth controls share a broad carrier. At the root and the nose
  // tip preserve the midline and its tangent. Widen each transition
  // towards the cheek so neighbouring offsets cannot form a shelf.
  const span=p.mouthAt-n
  const midGain=.23+.77*smoother(.115,.177,p.nose)
  function sections(a,d){
   const m=p.mouthAt, u=a*a, q=u/.4624, flank=q*exp(1-q)
   const roll=smoother(1,.735,a), sideWeight=smoother(.01,.57,a)
   const pad=1-exp(-u/.021)
   // Ramp continuously into the brow instead of stacking a short
   // forehead displacement directly above the inner canthus.
   const rise=max(0,rootD+.102*pad-d)
   const distance=rise*rise/hypot(rise,.026)
   const brow=p.foreSet*(1-gauss(distance,.191+.043*pad+.036*smoother(-.018,.056,p.foreSet)))*smoother(-1.03,-.54,d)*gauss(a,.575)
   const orbit=flank*(p.browSet*gauss(d+.206,.19)+p.socketSet*gauss(d-.18,.158))
   const bed=p.noseBed*(1-exp(-.5*u/.012))*gauss(a,.33)*gauss(d-n,.193)
   // Replace the hard onset below the tip with a C2 ramp and a
   // partition of unity between the midface, lip bed and chin.
   const fl=1-exp(-u/.042)
   const below=smoother(n-.255*fl,n+.75*span+.068*fl,d)
   const chin=smoother(m-.10,.887,d)
   const upper=gauss(d-(n+.47*span),.096+.125*fl)
   const oral=below*lerp(p.lipSet*gauss(d-m,.144+.070*fl),p.chinSet,chin)
   const mid=p.midSet*upper*below*gauss(a,.39)*midGain
   const onAxis=smoother(n,n+(.625+.115*smoother(.19,.135,p.nose))*span,d)
   const centre=onAxis*(p.lipSet*gauss((d-m)/span,.39)+p.chinSet*smoother(-.15,.67,(d-m)/(1-m))+p.midSet*gauss((d-n)/span-.50,.352)*midGain)
   const contact=gauss(a,.084)*(centre-mid-oral)
   const plane=flank*(p.malarSet*gauss(d-.438,.17)+p.jawSet*gauss(d-.735,.19))
   const side=gauss(a-.902,.152)*(p.templeSet*gauss(d+.05,.28)+p.jawRoll*gauss(d-.66,.211))
   const end=smoother(1,.79,d)
   return ((bed+orbit+brow+mid+plane)*roll+side+contact)*end+oral*(1-end*(1-(1-.83*flank)*roll))
  }
  const fair=amount>0?fairPatch(false):null
  const broad=fair?fairPatch(true):null
  function core(u,t){
   const x=abs(u*width(t,p)),y=ordinate(t,p)
   // Redistribute the transverse section after fairing. Keep the sagittal
   // curve, mouth coordinates and lateral envelope fixed. The short rounded
   // crest broadens toward the root. C2 falloff ends before the cheek.
   if(p.noseSharp>0 && abs(u)<.33 && t<.078 && t> -n-.175){
    const a=abs(u), d=-t
    const rise=.50*smoother(-.078,.55*n,d)+.50*smoother(.46*n,n,d)
    const gain=p.noseSharp*rise*smoother(n+.175,n+.018,d)
    const shift=(.043+.031*roundedMix)*(1-exp(-a/.029))*(1-a/.33)**3
    u+=Math.sign(u)*gain*shift
   }
   const k=fair?amount*smoother(.877,.591,abs(u))*smoother(.754,.309,t)*smoother(-.848,-.595,t):0
   let z=k===1?0:support(u,t)
   if(k<1)z+=sections(x/max(1e-9,width(t,p)),-t)
   if(k>0){
    const v=abs(u),d=-t
    const tip=gauss(d-n,.112+.114*n)
    z=lerp(z,lerp(broad(v,t),fair(v,t),tip),k)
   }
   return z
  }
  // Fit broad, low-frequency sections in polar coordinates. Both poles
  // have a single depth. Continue the sides through the tangent so that
  // filtering does not flatten the contour where the front chart ends.
  function envelope(top){
   const pole=top?crown:-1
   const U=16,V=top?19:23,S=PI/(2*U),T=PI/(2*V)
   const end=core(0,pole),table=[]
   for(let j=0;j<=V+2;j++){
    const t=pole*cos(j*T),row=[]
    for(let i=0;i<=U;i++){
     const a=sin(i*S)
     row.push(j?core(a,t):end)
    }
    table.push(row)
   }
   const value=(i,j)=>{
    const row=table[abs(j)]
    i=abs(i)
    const v=i>U?2*row[U]-row[2*U-i]:row[i]
    return j<0?2*end-v:v
   }
   // Smooth residuals first across the arch, then along its meridians.
   // Use an even extension at the centre to preserve the sagittal tangent.
   const f=[],tmp=[]
   for(let j=0;j<=V;j++){
    const row=[]
    for(let i=0;i<=U;i++){
     const a=k=>(value(i-2,k)+4*value(i-1,k)+6*value(i,k)+4*value(i+1,k)+value(i+2,k))/16
     row.push((a(j-2)+4*a(j-1)+6*a(j)+4*a(j+1)+a(j+2))/16)
    }
    tmp.push(row)
   }
   // Recover the low-frequency depth removed by averaging a convex
   // surface. A second, broader pass estimates the curvature bias.
   const avg=(i,j)=>{
    const row=tmp[min(V,abs(j))]
    i=abs(i)
    const v=i>U?2*row[U]-row[2*U-i]:row[i]
    return j<0?2*end-v:v
   }
   for(let j=0;j<=V;j++){
    const row=[]
    for(let i=0;i<=U;i++){
     const a=k=>(avg(i-2,k)+4*avg(i-1,k)+6*avg(i,k)+4*avg(i+1,k)+avg(i+2,k))/16
     const mean=(a(j-2)+4*a(j-1)+6*a(j)+4*a(j+1)+a(j+2))/16
     row.push(lerp(tmp[j][i],mean,top?-.79:-.92))
    }
    f.push(row)
   }
   // Near the chin, suppress paired vertical furrows by carrying the
   // lateral roll across the entire contracting cross-section.
   if(!top)for(let j=1;j<=V;j++){
    const row=f[j],d=cos(j*T),k=smoother(.41,.88,d)
    const mid=row[0],edge=row[U]
    for(let i=1;i<U;i++){
     const c=cos(i*S)
     row[i]=lerp(row[i],edge+(mid-edge)*c*(1-.68*c*c*(1-c*c)),k*.68)
    }
   }
   function sample(i,j){
    const row=f[min(V,abs(j))]
    i=abs(i)
    const v=i>U?2*row[U]-row[2*U-i]:row[i]
    return j<0?2*end-v:v
   }
   const spline=(a,b,c,d,t)=>b+(c-b)*t+((a-2*b+c)*(1-t)**3+(b-2*c+d)*t**3)/6
   return (u,t)=>{
    const x=Math.asin(min(1,abs(u)))/S,y=Math.acos(clamp(t/pole,0,1))/T
    const i=Math.floor(x),j=Math.floor(y)
    const row=k=>spline(sample(i-1,k),sample(i,k),sample(i+1,k),sample(i+2,k),x-i)
    return spline(row(j-1),row(j),row(j+1),row(j+2),y-j)
   }
  }
  const dome=envelope(true),chin=envelope(false)
  function skinBase(u,t){
   const x=abs(u*width(t,p)),y=ordinate(t,p),a=abs(u)
   const side=smoother(.24,.66,a)
   const stop=n+.34*(p.mouthAt-n)
   // Both envelopes must release the core at eye level. A nonzero chin
   // weight here creates a depth step that also contaminates the normals.
   const w=t>0?smoother(.002,.565,t):smoother(lerp(stop,0,side),lerp(.81,.413,side),-t)
   let z=w===1?0:core(u,t)
   if(w>0)z=lerp(z,(t>0?dome:chin)(u,t),w)


   return z
  }
  // Relax the short return between the dome and the nasal root, in
  // chart space so the orbit keeps the same transverse coordinates.
  const traced=p.lipTrace?lipLine(p):null
  function naturalZ(u,t){
   const x=abs(u*width(t,p)),y=ordinate(t,p)
   let z=skinBase(u,t)
   // Near the pole, use one shared displacement so the sagittal
   // control never splits the tip into separate depth samples.
   if(p.chinTipZ)z+=p.chinTipZ*smoother(.55,.83,-t)*max(0,-t)**9
   if(localBasis)for(const [k,w] of localBasis(u*width(t,p),y))z+=w*(p[k]||0)
   if(t>0&&t<.59&&abs(u)<.50){
    const gain=.85*smoother(.074,.233,t)*smoother(.59,.34,t)*smoother(.50,.214,abs(u))
    const step=.071
    const pair=k=>skinBase(u,t+step*k)+skinBase(u,t-step*k)
    z+=gain*(pair(2)+4*pair(1)-10*z)/16
   }
   const d=abs(x)/(.5*p.mouth)
   // Lift a broad cheek patch relative to the local jaw width. Both
   // the central profile and silhouette retain their original tangents.
   if(p.cheekPad){
    const s=abs(u),radius=clamp(.11+.61*p.mouth,.21,.39)
    const pad=(x/radius)**2
    const height=gauss(t+p.mouthAt-.046,.205)*smoother(.23,.47,-t)*smoother(1,.79,-t)
    z+=.046*p.cheekPad*pad*exp(1-pad)*(1-smoother(.67,1,s))*height
   }
   // The local fold peaks at the corner, then returns to the cheek.
   if(p.cornerDepth){
    const v=y+p.mouthAt*p.height-p.smile*d*d*exp(1-d*d)
    const reach=min(.115,.39*p.mouth),beyond=(x-.5*p.mouth)/reach
    const notch=1.4*d*d/(.4+d*d)*gauss(beyond,1.14)*smoother(3.35,2,beyond)
    const roll=min(.078,.29*p.mouth)+.058*smoother(-.5,1.65,beyond)
    z-=min(p.cornerDepth,cornerLimit(p))*notch*gauss(v,roll)*(1-smoother(0,.10,p.mouthGap))*(1-smoother(.55,.94,abs(u)))*smoother(.23,.46,-t)
   }
   if(traced){
    const sx=u*width(t,p),radial=abs(sx-p.lipShift)*2/p.mouth
    if(radial<1&&abs(y+p.mouthAt*p.height)<.49){
     const hi=traced.roll(sx,0),lo=traced.roll(sx,1)
     const f=(1-radial**5)**2
     const gain=(1+19*(p.lip-.007))*(1-.55*smoother(.12,.32,p.mouthGap))
     const length=min(1,p.mouth/.19)*(1-.25*radial**2)
     const edge=(d,r,h,offset)=>{
      const t=d/(r*length)
      if(t<0||t>=3.1)return 0
      const roll=t<1?sin(.5*PI*t):exp(-1.56*(t-1)**2)*smoother(3.1,2.5,t)
      return gain*h*roll+offset*smoother(3.1,1,t)*smoother(0,.65,t)
     }
     z+=f*(edge(y-hi,.011,p.upperRoll,.5*p.lipOffset)+edge(lo-y,.012,p.lowerRoll,-.5*p.lipOffset))
    }
    return z
   }
   if(d<1.45){
    const g=y-upperY(p)-p.smile*min(1,d*d),b=p.mouthGap
    const lower=g+b*(.225+.775*sqrt(max(0,1-min(.984,d)**2.4)))
    const f=smoother(1,.35,d)
    const gain=1+19*(p.lip-.007)
    const a=gain*p.upperRoll,c=gain*p.lowerRoll
    // Blend the relative roll into one shared contact line at rest.
    const range=max(.018,b)
    const offset=.5*p.lipOffset*(gauss(max(0,g),.034)*smoother(-range,0,g)-gauss(min(0,lower),.036)*smoother(range,0,lower))
    const upper=a*(gauss(g-.020,.014)-.85*gauss(g+.001,.008))
    const under=c*(gauss(lower+.021,.017)-.94*gauss(lower-.001,.009))
    z+=f*smoother(.067,.035,t+p.mouthAt)*(offset+upper+under-.18*c*gauss(lower+.064,.029)+.002*gauss(g,.016))
   }
   return z
  }

  // Build the hidden meridian once. Work in physical heights so the
  // inflection stays above the eye even when the lower face is shortened.
  const guide=(()=>{
   if(!p.hiddenFore&&!p.hiddenRoot)return null
   const axis=y=>naturalZ(0,inverseY(y,p))
   const crest=.69,root=.146,join=-n*h*(p.rootReach||.52)
   const high=axis(crest),eye=axis(0),end=axis(join)
   const bottom=min(eye-.013,axis(root)-.023,end-.016)
   const peak=max(high,eye+.008,bottom+.055)
   const L=crest-root,D=peak-bottom
   // Endpoint curvatures of the shared cosine arc. The return into
   // the nose uses only positive powers to avoid a second indentation.
   const curve=D*PI*PI/(2*L*L),span=root-join,rise=end-bottom
   const slope=(axis(join-.001)-axis(join+.001))/.002
   const ratio=clamp(slope*span/rise,2.02,10)
   const a=clamp(curve*span*span/(2*rise),.12,.72)
   const power=(ratio-2*a)/(1-a)
   const target=y=>{
    if(y>=crest)return peak-.5*min(curve,.84)*(y-crest)**2
    if(y>=root)return bottom+D*(.5-.5*cos(PI*(y-root)/L))
    const u=(root-y)/span
    return bottom+rise*(a*u*u+(1-a)*u**power)
   }
   const cache=new Map()
   return (x,y)=>{
    if(y<=join||y>=1.35||x>=.82)return 0
    let v=cache.get(y)
    if(v===undefined){
     const w=lerp(p.hiddenRoot||0,p.hiddenFore||0,smoother(.23,.53,y))
     const gate=smoother(join,join+.19*span,y)*smoother(1.35,.88,y)
     v=w*gate*(target(y)-axis(y))
     if(cache.size<4000)cache.set(y,v)
    }
    // Spread the change across the glabella. Leave the orbit and the
    // temple independent, with a wider blend over the forehead.
    const breadth=lerp(.36,.82,smoother(.16,.71,y))
    return v*smoother(breadth,.022,x)
   }
  })()
  // Fit the upper silhouette as a continuous convex vault, preserving
  // the orbit, lateral tangent and the common crown point.
  const foreBase=p.foreArc?naturalZ(0,0):0
  function vaultZ(u,t,z){
   if(!p.foreArc||t<=0)return z
   const peak=.30, v=clamp((t-peak)/(crown-peak),0,1)
   const rise=(p.foreBulge||0)*smooth(0,peak,t)
   const h=foreBase+rise
   const drop=lerp(1-sqrt(max(0,1-v*v)),v**1.58,p.foreSweep||0)
   const axis=lerp(h,-.86,drop)
   const c=sqrt(max(0,1-u*u))
   const dome=-.86+(axis+.86)*c*(1+.105*u*u)
   const w=smoother(.0,.36,t)
   const near=axis+(z-naturalZ(0,t))
   return lerp(z,lerp(near,dome,w),p.foreArc*lerp(smoother(1,.09,abs(u))*smoother(0,.09,t),1,w))
  }
  function zAt(u,t){
   const z=vaultZ(u,t,naturalZ(u,t))
   return guide?z+guide(abs(u*width(t,p)),ordinate(t,p)):z
  }
  const rawZ=(x,y)=>{const t=inverseY(y,p);return zAt(x/width(t,p),t)}
  // The chart has no observed skin inside the opening. Interpolate a smooth
  // virtual lid there instead of using the spline hole as a collision surface.
  function at(x,y){
   const q=2*(abs(x)-eyeX)/eyeW,z=rawZ(x,y)
   if(abs(q)>=1||abs(y)>.46)return z
   const hi=rim(q,1,0)[1],lo=rim(q,-1,0)[1]
   if(y>=hi||y<=lo)return z
   const k=(y-lo)/(hi-lo)
   const target=lerp(rawZ(x,lo),rawZ(x,hi),k)+.014*(1-q*q)*(4*k*(1-k))
   return lerp(z,target,smooth(.999,.79,abs(q)))
  }
  function xyz(u,t){
   let z=zAt(u,t)
   // Keep a forward ear root behind the cheek strip on short faces.
   // Compress only the last part of the temple, preserving the front contour.
   if(p.ears && abs(u)>.95){
    const edge=zAt(1,t),start=zAt(.95,t),depth=max(0,-edge-p.earBase+.126)
    const span=max(.2,start-edge),r=clamp((start-z)/span,0,1)
    const shift=min(.46*span,depth*depth/(depth+.021))
    z+=shift*r*r*(2-r)*smoother(-.65,-.26,t)*smoother(.96,.36,t)
   }
   return [u*width(t,p),ordinate(t,p),z]
  }
  const centerline=(at(...openings[0])+at(...openings[1]))/2
  let iz
  // A stylized, dished optical patch, not a sphere. The last ring rolls back.
  const rx=.5*p.irisW,ry=rx*p.aspect
  function irisRel(x,y){
   const a=(x-ix)/rx,b=(y-iy)/ry,r=hypot(a,b)
   return -(x-ix)*tan(rad*p.yawI)+(y-iy)*tan(rad*p.leanI)
    +p.bowl*((a*a+p.ratio*b*b)/.64)*pow((.64+.045)/(r*r+.045),.25)
    -p.bowl*.40*smooth(.864,1,r)
  }
  iz=centerline-p.inset-irisRel(ix,0)
  let guard=Infinity
  for(let i=0;i<88;i++){
   const angle=TAU*i/88
   for(const r of [0,.25,.5,.72,.84,.92,.97,1]){
    const x=ix+rx*r*cos(angle),y=iy+ry*r*sin(angle)
    guard=min(guard,at(x,y)-irisRel(x,y)-.023+.028*smooth(.55,.98,r))
   }
  }
  iz=min(iz,guard)
  // Keep the optical center still when only a hidden outer edge is too close.
  // Ease that small area behind the real or closing lid instead of shifting the entire disk.
  const iris=(x,y)=>{
   const z=iz+irisRel(x,y),cap=at(x,y)-.027
   if(z<cap-.006)return z
   if(z>cap+.006)return cap
   return z-.012*((z-cap+.006)/.012)**2*.5
  }
  const anchors={left:[-1,0],right:[1,0],chin:[0,-p.height],nose:[0,-p.noseAt*p.height],
   lip:[0,-p.mouthAt*p.height],mouth:[p.mouth/2,-p.mouthAt*p.height+p.smile],
   inner:rim(-1,1,0),outer:rim(1,1,0),upper:rim(0,1,0),lower:rim(0,-1,0),
   iris:[ix,iy],limbus:[ix+rx,iy],brow:[p.eyeX+(p.browBulk?p.browOffset:0),p.browY+browBase(p)],jaw:[width(-.72,p),-.72*p.height]}
  if(traced){anchors.lip=[0,traced.at(0,0)];anchors.mouth=traced.rows[0][54]}
  return {p,at,xyz,zAt,rawZ,rim,ix,iy,iz,rx,ry,iris,unmoved,openings,lift,anchors,centerline}
 }

 function patch(name,group,side=0){
  const v=[],c=[],f=[]
  const add=(p,col)=>{v.push(p);c.push(col);return v.length-1}
  function quad(a,b,d,e,flip=false){f.push(flip?[e,d,b,a]:[a,b,d,e])}
  // Consecutive rings pass from inside to outside, CCW.
  function connect(a,b,flip=false,closed=true){
   for(let i=0;i<(closed?a.length:a.length-1);i++){
    let j=(i+1)%a.length
    quad(a[i],b[i],b[j],a[j],flip)
   }
  }
  function center(a,k,flip=false,open=false){
   for(let i=0;i<a.length-(open?1:0);i++){const j=(i+1)%a.length;f.push(flip?[k,a[j],a[i]]:[k,a[i],a[j]])}
  }
  return {v,c,f,name,group,side,add,quad,connect,center}
 }
 const seq=(n,fn)=>Array.from({length:n},(_,i)=>fn(i))
 const ramp=(n,lo,hi)=>seq(n,i=>lerp(lo,hi,(i+1)/n))
 const add3=(a,b)=>[a[0]+b[0],a[1]+b[1],a[2]+b[2]]
 function faceColor(q,p,swatch){
  const x=abs(q[0]),y=q[1]
  const blush=gauss(x-.54,.193)*gauss(y+.292,.099)
  const eye=gauss(x-p.eyeX,.22)*gauss(y-.118,.142)
  const tip=gauss(x,.054)*gauss(y+p.height*p.noseAt,.052)
  const lip=gauss(p.lipTrace?q[0]-p.lipShift:x,p.mouth*.37)*gauss(y+p.height*p.mouthAt+(p.lipTrace?.5*p.mouthGap:.02)-p.smile*min(1,(2*x/p.mouth)**2),.036)
  // Paired marks are an explicit style choice, independent of the palette.
  const nostrils=c=>{
   if(!(p.nostrilShade>0))return c
   const v=y+p.height*p.noseAt
   const shadow=.19*p.nostrilShade*gauss(x,.072)*gauss(v+.063,.023)
   const mark=.32*p.nostrilShade*gauss(x-.033,.018)*gauss(v+.066,.013)
   return mix(mix(c,[.662,.335,.204],shadow),[.52,.271,.176],mark)
  }
  if(swatch===13){
   const shadow=gauss(x-p.eyeX,.29)*gauss(y-.045,.145)
   const c=mix([.847,.704,.684],[.592,.242,.252],.095*blush+.245*shadow+.115*tip+.32*lip)
   return nostrils(c)
  }
  if(swatch===12){
   const tint=.18*gauss(x-.59,.203)*gauss(y+.224,.129)+.22*eye
   let c=mix([1,.947,.916],[.856,.488,.455],tint)
   c=mix(c,[.674,.393,.382],.10*lip+.115*tip)
   return nostrils(c)
  }
  if(swatch===11){
   const under=gauss(x-p.eyeX,.25)*gauss(y+.112,.119)
   let c=mix([.923,.827,.816],[.774,.437,.484],.27*under+.115*blush+.38*eye)
   c=mix(c,[.663,.362,.396],.18*lip)
   return nostrils(mix(c,[1,.963,.919],.58*tip))
  }
  if(swatch===10){
   let c=mix([.957,.844,.799],[.966,.617,.618],.31*blush)
   c=mix(c,[.641,.326,.364],.18*eye+.088*tip+.24*lip)
   return nostrils(c)
  }
  if(swatch===9){
   let c=mix([1,.895,.805],[1,.55,.54],.43*gauss(x-.683,.195)*gauss(y+.323,.132))
   c=nostrils(mix(c,[.662,.335,.204],.21*eye))
   return mix(c,[.886,.47,.345],.46*lip)
  }
  if(swatch===8){
   const t=abs(x),puff=gauss(t-.64,.198)*gauss(y+.30,.073)
   let c=mix([1,.918,.864],[.869,.793,.737],.89)
   c=mix(c,[.999,.604,.63],puff*.252)
   c=mix(c,[.660,.37,.36],.19*eye+.082*tip)
   c=mix(c,[.979,.859,.763],.126*gauss(y+.29,.23)*gauss(x,.32))
   const along=smooth(.25,.96,x),tone=.29*smooth(-.05,.53,y)*(1-.74*smooth(.59,1.24,y))+.18*along*gauss(y-.025,.353)
   c=mix(c,[.447,.33,.333],tone)
   const fleck=gauss(x-(p.eyeX+p.eyeW*.407),.02)*gauss(y+p.eyeH*.549,.018)
   c=mix(c,[1,.972,1],.644*fleck)
   c=mix(c,[.937,.575,.45],.16*gauss(y+p.mouthAt*p.height+(p.mouthGap||0)*.49,.143)*gauss(x,.192))
   return nostrils(c)
  }
  let c=mix([1,.917,.864],[1,.622,.627],blush*.65)
  c=mix(c,[.781,.41,.442],.42*eye)
  c=mix(c,[1,.588,.535],.56*tip)
  c=mix(c,[.927,.474,.525],.57*lip)
  return nostrils(c)
 }
 // Check the same boundary as the face grid at both blink endpoints.
 // The cached chart is independent of iris position, nose, palette and blink.
 const chartEdges=(()=>{
  const r=[],put=(i,j)=>r.push([lerp(.14,.95,i/24),lerp(-.36,.36,j/18)])
  for(let j=9;j<18;j++)put(24,j)
  for(let i=24;i>0;i--)put(i,18)
  for(let j=18;j>0;j--)put(0,j)
  for(let i=0;i<24;i++)put(i,0)
  for(let j=0;j<9;j++)put(24,j)
  return r
 })()
 const shapeKeys=['eyeX','eyeW','eyeH','slant','corner','arch','sharpen','arcMix','arcSoft','height','jaw','temple','taper','chinEase','faceArc','jawArc',...arcKeys]
 const orbitCache=new Map(),orbitFor=new WeakMap()
 function keepLidsValid(p){
  const source={...p}
  for(let pass=0;pass<=8;pass++){
   if(pass){
    // Ease only incompatible combinations. A single drag may impose both
    // very high local curvature and an impossibly narrow outer skin collar.
    const factor=[1,.98,.94,.86,.72,.56,.36,.17,0][pass]
    for(const k of ['slant','corner','arch','sharpen','arcMix'])p[k]=source[k]*factor
    p.eyeW=source.eyeW*(.88+.12*factor)
    p.eyeH=min(source.eyeH,p.eyeW*1.35)
    fitEnvelope(p)
   }
   const key=shapeKeys.map(k=>p[k]).join(',')
   let fit=orbitCache.get(key)
   if(!fit){
    fit=socketChart(p,lids(p),chartEdges)
    if(orbitCache.size>=8)orbitCache.delete(orbitCache.keys().next().value)
    orbitCache.set(key,fit)
   }
   if(!fit.changed){orbitFor.set(p,fit);return}
  }
  throw Error('Realign the eyelid boundary.')
 }
 function socketChart(p,a,ref,pass=0){
   const count=ref.length,rings=9
   const cx=p.eyeX
   const rr=seq(count,k=>{
    const q=k*TAU/count
    const [x,y]=a.rim(cos(q),sin(q)<0?-1:1,0)
    const t=inverseY(y,p)
    return [x/width(t,p),t]
   })
   const lanes=[rr]
   for(let k=1;k<rings;k++){
    const u=k/rings,e=u*(.58+.42*u)
    lanes.push(rr.map((r,i)=>[lerp(r[0],ref[i][0],e),lerp(r[1],ref[i][1],e)]))
   }
   lanes.push(ref)
   // Tangential relaxation in the 2-D chart. The true rim and neighbors remain attached.
   for(let pass=0;pass<11;pass++){
    const row=lanes.map(a=>a.map(b=>b.slice()))
    for(let k=1;k<rings;k++)for(let i=0;i<count;i++)for(let d=0;d<2;d++){
     const nei=row[k][(i+1)%count][d]+row[k][(i+count-1)%count][d]
     const oth=row[k-1][i][d]+row[k+1][i][d]
     lanes[k][i][d]=.23*row[k][i][d]+.21*nei+.175*oth
    }
   }
   // One abscissa for the open and closed chart. With shared x positions
   // every triangle's projected area is affine through the complete blink.
   const chart=lanes.map((lane,k)=>lane.map(([u,t],i)=>{
    const angle=TAU*i/count,side=sin(angle)<0?-1:1
    const q=cos(angle),[x,y]=a.rim(q,side,0),end=a.rim(q,side,.98)[1]
    if(!k)return [x,y,end,0]
    const tx=u*width(t,p),ty=ordinate(t,p)
    if(k===rings)return [tx,ty,ty,0]
    const q1=clamp(2*(tx-cx)/p.eyeW,-1.24,1.24)
    const mask=smooth(.61,.96,abs(q))*smooth(4,1,k)*smooth(.31,.135,abs(q1-q))
    const slope=(p.slant*.5+p.corner*(q+q1))*(q1-q)*mask
    const dy=.19*p.eyeH*.98*(q+q1)*(q1-q)*mask
    return [tx,ty+slope,ty+slope+(end-y)*(1-k/rings)**1.55+dy,1]
   }))
   if(pass===0){
   for(const i of [0,count/2]){
    const s=i===0?1:-1,H=chart[0][i],E=chart[1][i]
    const P=chart[0][(i+1)%count],Q=chart[0][(i+count-1)%count]
    const dx=s*min(.017,max(.003,s*(E[0]-H[0])))
    E[0]=H[0]+dx
    for(let j=1;j<=2;j++){
     const k=(P[j]-H[j])/(P[0]-H[0]),l=(Q[j]-H[j])/(Q[0]-H[0])
     const f=(E[j]-H[j])/dx,guard=min(.15,.27*abs(k-l))
     E[j]=H[j]+dx*clamp(f,min(k,l)+guard,max(k,l)-guard)
    }
   }
   }else{
   const endX=[0,count/2].map(i=>{
    const s=i?-1:1,H=chart[0][i],P=chart[0][(i+1)%count],Q=chart[0][(i+count-1)%count]
    const slope=[0]
    for(let j=1;j<=2;j++){
     const k=(P[j]-H[j])/(P[0]-H[0]),l=(Q[j]-H[j])/(Q[0]-H[0])
     const guard=min(.20,.4*abs(k-l))
     slope.push(clamp(0,min(k,l)+guard,max(k,l)-guard))
    }
    const room=s>0?.949*width(inverseY(min(0,H[1]),p),p)-H[0]:H[0]-.14*width(inverseY(H[1],p),p)
    return {s,H,slope,step:min(.013,.145*room,.018/(1+.36*max(abs(slope[1]),abs(slope[2]))))}
   })
   for(let k=1;k<=8;k++){
    const blend=smooth(2,9,k)
    for(let i=0;i<count;i++){
     const angle=i*TAU/count,q=cos(angle),h=sin(angle)
     const P=chart[k][i],R=chart[0][i]
     const {s,H,slope,step}=endX[q>=0?0:1]
     const t=pow(abs(q),15),dx=s*step*t*k
     const K=pow(min(1,abs(h)*1.5),.7)
     const wantX=R[0]+dx
     P[0]=lerp(wantX,P[0],blend)
     for(const j of [1,2]){
      const inside=h>0?ordinate(.36,p)-R[j]:R[j]+.36*p.height
      const dy=Math.sign(h)*K*(1-exp(-.21*k))/.21*min(0.07,0.4*inside)
      P[j]=lerp(R[j]+slope[j]*dx+dy,P[j],blend)
     }
    }
   }
   }
   function unfold(A,B,C,j){
    const dx=B[0]-A[0],dy=B[j]-A[j],ex=C[0]-A[0],ey=C[j]-A[j]
    const area=dx*ey-dy*ex
    const minArea=(j===1?.00000032:.000000015)*p.eyeH/.33
    if(area>=minArea)return 0
    const av=A[3],bv=B[3],cv=C[3]
    const w=av*((dy-ey)**2+(ex-dx)**2)+bv*(ex*ex+ey*ey)+cv*(dx*dx+dy*dy)
    const f=(minArea-area)*1.13/max(.000000000001,w)
    A[0]+=av*f*(dy-ey); A[j]+=av*f*(ex-dx)
    B[0]+=bv*f*ey;B[j]-=bv*f*ex;C[0]-=cv*f*dy;C[j]+=cv*f*dx
    return 1
   }
   const cells=[]
   for(let k=0;k<rings;k++)for(let i=0;i<count;i++){
    const n=(i+1)%count
    cells.push([chart[k][i],chart[k+1][i],chart[k+1][n],chart[k][n]])
   }
   const pending=new Uint8Array(cells.length).fill(1)
   let iter=0,changed=0
   for(;iter<(pass?620:225);iter++){
    changed=0
    for(let z=0;z<cells.length;z++){
     const i=iter%2?cells.length-1-z:z
     if(!pending[i])continue
     pending[i]=0
     const [A,B,C,D]=cells[i]
     let adjust=0
     for(let j=1;j<=2;j++)adjust+=unfold(A,B,C,j)+unfold(A,C,D,j)+unfold(B,C,D,j)+unfold(B,D,A,j)
     if(!adjust)continue
     changed++
     const k=i%count
     for(let l=i>=count?i-count:i;l<=min(i+count,cells.length-1);l+=count){
      pending[l+(k===count-1?1-count:1)]=pending[l]=pending[l+(k===0?count-1:-1)]=1
     }
    }
    if(!changed)break
   }
   if(changed){
    let score=Infinity
    for(const [a,b,c,d] of cells){
     for(let j=1;j<=2;j++){
      const det=(A,B,C)=>(B[0]-A[0])*(C[j]-A[j])-(B[j]-A[j])*(C[0]-A[0])
      score=min(score,det(a,b,c),det(a,c,d),det(b,c,d),det(b,d,a))
     }
    }
    if(!pass&&score<1.e-9)return socketChart(p,a,ref,1)
    if(score>1.e-11)changed=0
   }
   return {chart,iter,changed}
 }
 function build(o={},palette=0,morphFrom=null){
  palette=validPalette(palette)
  const p=limit(o)
  if(p.lashPreset!==0)throw new Error("Animake supports procedural lashPreset 0 only; embedded preset meshes are excluded.")
  const a=surface(p),objs=[]
  const add=(...args)=>{const m=patch(...args);objs.push(m);return m}
  const g=add('Surface','skin'),{xyz,at,iris,ix,iy,rx,ry}=a
  // The continuous skin is sampled on strips and annuli of unequal
  // density. Use its actual tangent plane for smooth shading. At the
  // outer boundary and poles, ease back to geometric normals. Geometry,
  // silhouette and collision checks always use the sampled positions.
  g.tangents=norm=>{
   const cache=new Map(),eps=.000073
   for(let i=0;i<(g.foreCount||g.v.length);i++){
    // The two lips have the same position at rest, but distinct
    // one-sided normals. Never average across the contact crease.
    if(i>=g.lipStart&&i<g.lipEnd)continue
    const [xx,y]=g.v[i],x=abs(xx),t=inverseY(y,p)
    if(t<-.965||t>.735)continue
    const u=x/width(t,p)
    // The orbital annulus meets the regular cheek rows at u <= .95.
    // Keep this join entirely on the same tangent field. Geometric
    // averages are biased by the different edge lengths on either side.
    // Fade only on the outermost strips, before the chart turns vertical.
    if(u>=.998)continue
    const weight=smoother(.998,.977,u)*smoother(-.965,-.796,t)*smoother(.735,.403,t)
    const ax=p.lipTrace?xx:x
    const key=Math.round(ax*1e7)*3e7+Math.round(y*1e7)
    let dir=cache.get(key)
    if(!dir){
     const field=p.blink>0&&abs(x-cx)<=.5*p.eyeW&&abs(y)<.41?a.at:a.rawZ
     const tx=field(ax-eps,y)-field(ax+eps,y),ty=field(ax,y-eps)-field(ax,y+eps)
     const len=hypot(tx,ty,2*eps)
     dir=[tx/len,ty/len,2*eps/len];cache.set(key,dir)
    }
    const id=i*3
    const nx=lerp(norm[id],(p.lipTrace?1:Math.sign(xx))*dir[0],weight),ny=lerp(norm[id+1],dir[1],weight),nz=lerp(norm[id+2],dir[2],weight)
    const len=hypot(nx,ny,nz)
    norm[id]=nx/len;norm[id+1]=ny/len;norm[id+2]=nz/len
   }
  }
  const cx=p.eyeX
  // Parametric grid: close meridians for the bridge and a continuous annulus at each orbit.
  const us=[0,.013,.027,.044,.064,.087,.112,.14,...ramp(24,.14,.950),.965,.977,.987,.994,.9985,1]
  const ts=[-.995,-.982,-.965,-.943,-.917,-.886,-.852,-.816,-.78,
   ...ramp(14,-.78,-.55),...ramp(10,-.55,-.36),...ramp(18,-.36,.36),
   ...ramp(9,.36,.84),...ramp(9,.84,1.38),1.44,1.49,1.54,1.585,1.625,1.660,1.691,1.717,1.738,1.751,1.758]
  // Fixed row count across the top-cut parameter and blend shapes.
  if(p.ears)ts.splice(60,ts.length-60,...ramp(10,.84,p.maskTop))
  const nx=us.length-1,ny=ts.length-1,i0=7,i1=i0+24,j0=32,j1=j0+18
  const U=i=>Math.sign(i)*us[abs(i)]
  const padded=smoother(.38,.99,p.cheekSoft||0)
  const node=(u,t)=>{
   // Reuse the central loops. Give a blunt apex more lateral space and
   // blend back to the unchanged boundaries of the eye and mouth charts.
   if(padded&&abs(u)<.14&&t>-.474&&t<0){
    const weight=padded*smoother(-.474,-.403,t)*smoother(0,-.118,t)
    u+=.014*weight*sin(PI*u/.14)
   }
   let q=xyz(u,t);return g.add(q,faceColor(q,p,palette))
  }
  // Concentrate rows on the narrow ridge, with extra resolution above
  // the tip and a graded return to the unchanged orbital annulus.
  const jN=26,jM=41
  const extra0=j0,extra1=jM-1
  // Use an inverse angle map to distribute an unchanged number of rows.
  // Evaluate at a fixed projection so the same indices lie on the same
  // meridians and heights when the projection slider or a morph key moves.
  const ridgeT=(()=>{
   const n=p.noseAt,scale=.035-.014*padded,width=.055
   const L=n-rootD,k=noseExponent(n)
   const eps=(1+.419*padded)*p.height*L*L/((k+3.4)*.80)
   const phi=x=>Math.atan(x/eps)-Math.atan(x/width)
   const cache=new Map()
   return t=>{
    if(cache.has(t))return cache.get(t)
    const r=t+n,sign=Math.sign(r),span=sign>0?n+ts[jM]:-n-ts[jN],line=phi(span)/span
    let lo=0,hi=span
    for(let i=0;i<26;i++){
     const s=(lo+hi)/2
     if(s+scale*(phi(s)-s*line)<abs(r))lo=s;else hi=s
    }
    const y=-n+sign*(lo+hi)/2
    cache.set(t,y)
    return y
   }
  })()
  function bridgeNode(i,t,third){
   const notch=third>extra0*3&&third<extra1*3&&(third-extra0*3)%2
   const shift=notch&&abs(i)===4?-Math.sign(i)*.0026:0
   let u
   if(abs(i)<=2){
    // Concentrate meridians around the center of a narrow bridge, fading
    // back into the normal rows before the lips and forehead.
    if(abs(i)===1&&third===3*jN+1)t+=(ts[jN+1]-ts[jN])*.08
    // A short, high bridge needs the shoulder row nearly level
    // with the spine. Keep a small positive diamond at the transition.
    if(abs(i)===1&&third===3*jM-1)t-=(ts[jM]-ts[jM-1])*.006
    const j=abs(i),s=j/2,b=lerp(clamp(.415*p.bridge**1.8,.16,.83),.749,padded)
    const w=smoother(-.452,-.405,t)*smoother(-.042,-.123,t)
    u=Math.sign(i)*lerp(j<=1?.013*j:.013+.014*(j-1),.027*s*(b+(1-b)*s*s),w)
   }else u=U(i)
   const weight=smoother(.101,.034,abs(u))
   return node(u+shift,lerp(t,ridgeT(t),weight))
  }
  const ids=new Map()
  function grid(i,j){
   const id=j*512+i+128
   if(ids.has(id))return ids.get(id)
   let k=j>jN&&j<jM&&abs(i)<6?bridgeNode(i,ts[j],3*j):node(U(i),earRow(p,ts[j],nx-abs(i))+(p.ears ? .034*(1-U(i)**2)**2*smoother(.84,p.maskTop,ts[j]):0))
   ids.set(id,k);return k
  }
  for(let j=0;j<ny;j++)for(let i=-nx;i<nx;i++){
   if(j>=j0&&j<j1&&((i>=i0&&i<i1)||(i< -i0&&i>=-i1)))continue
   if(j>=jN&&j<jM&&i>=-7&&i<7)continue
   if(j>=4&&j<jN&&i>=-16&&i<16)continue
   g.quad(grid(i,j),grid(i+1,j),grid(i+1,j+1),grid(i,j+1))
  }
  const fine=[],central=[]
  const record=(row,t)=>central.push({row,t})
  for(let j=jN;j<jM;j++){
   const ts1=lerp(ts[j],ts[j+1],1/3),ts2=lerp(ts[j],ts[j+1],2/3)
   const double=j>=extra0&&j<extra1
   const sub=(k,t,b)=>bridgeNode(k-5,t,j*3+b)
   const in1=seq(11,k=>sub(k,ts1,1)),in2=seq(11,k=>sub(k,ts2,2))
   const low=seq(11,k=>grid(k-5,j)),high=seq(11,k=>grid(k-5,j+1))
   if(!central.length)record(low,ts[j])
   if(double){
    if(!fine.length)fine.push(low)
    for(let q=1;q<=6;q++){
     const t=lerp(ts[j],ts[j+1],q/6)
     const row=q%2?seq(11,k=>k===0||k===10?-1:bridgeNode(k-5,t,0)):[in1,in2,high][q/2-1]
     fine.push(row);record(row,t)
    }
   }else{
    const rows=[low,in1,in2,high]
    for(let k=0;k<3;k++)for(const i of [0,1,2,7,8,9]){
     g.quad(rows[k][i],rows[k][i+1],rows[k+1][i+1],rows[k+1][i])
    }
    record(in1,ts1);record(in2,ts2);record(high,ts[j+1])
   }
   // A 3-to-1 transition in quads on either side. No T junctions.
   for(const s of [-1,1]){
    const k=5+5*s,B=grid(s*6,j),C=grid(s*7,j),G=grid(s*6,j+1),F=grid(s*7,j+1)
    const D=node(s*.1115,ts1),E=node(s*.1095,ts2)
    g.quad(grid(s*5,j),B,D,in1[k],s<0)
    g.quad(in1[k],D,E,in2[k],s<0)
    g.quad(in2[k],E,G,grid(s*5,j+1),s<0)
    g.quad(B,C,F,D,s<0)
    g.quad(D,F,G,E,s<0)
   }
  }
  // Carry two fine rows into one with alternating inset diamonds.
  for(let j=0;j+1<fine.length;j++){
   for(const k of [1,2,7,8])g.quad(fine[j][k],fine[j][k+1],fine[j+1][k+1],fine[j+1][k])
   if(j%4===0)for(const s of [-1,1]){
    const l=s<0?1:9,r=l+s
    const [r0,r1,r2,r3,r4]=fine.slice(j,j+5)
    g.quad(r0[l],r0[r],r2[r],r1[l],s<0)
    g.quad(r1[l],r2[r],r3[l],r2[l],s<0)
    g.quad(r3[l],r2[r],r4[r],r4[l],s<0)
   }
  }
  // Two levels of transverse refinement close back into the same grid.
  // Each 2:1 transition uses three quads, including the center diamond.
  for(const s of [-1,1]){
   let prev
   const last=central.length-1
   central.forEach(({row,t},j)=>{
    const edge=min(j,last-j),intervals=edge===0?2:edge<3?4:8
    const cur=seq(intervals+1,k=>{
     const i=2*k/intervals
     if(Number.isInteger(i))return row[5+s*i]
     const notch=edge===3&&k%4===2
     return bridgeNode(s*i,t+(notch?(j===3?.0015:(-.0015+.00092*padded)*.09):0),0)
    })
    if(prev){
     if(prev.length===cur.length)g.connect(prev,cur,s>0,false)
     else{
      const flip=prev.length>cur.length
      const [sparse,dense]=flip?[cur,prev]:[prev,cur]
      const rev=flip!==(s<0)
      for(let k=0;k+2<sparse.length;k+=2){
       const [a,b,c]=sparse.slice(k,k+3),[d,e,f,h,i]=dense.slice(2*k,2*k+5)
       g.quad(a,b,e,d,rev);g.quad(b,c,i,h,rev);g.quad(b,h,f,e,rev)
      }
     }
    }
    prev=cur
   })
  }
  let south,north
  for(let end of (p.ears?[0]:[0,ny])){
   const k=node(0,end===0?-1:crown)
   if(end===0)south=k;else north=k
   g.center(seq(2*nx+1,i=>grid(i-nx,end)),k,end===0,true)
  }
  // Ring chart in the existing facial grid. It shares its boundary with
  // the cheeks and ridge, and only the inner rows follow the smile.
  let oralEdge=null
  {
   const ref=[],rim=[],qTop=upperY(p),h=p.mouthGap,r=p.mouth*.5
   const rh=.225
   const yAt=(u,top)=>{
    const ax=min(1,abs(u))
    return qTop+p.smile*u*u-h*(top?rh*(1-sqrt(max(0,1-ax**18))):rh+(1-rh)*sqrt(max(0,1-ax**2.4)))
   }
   const iMax=16,jBot=4,jTop=jN,jMid=(jTop+jBot)/2
   function addRef(i,j){
    // Mirror the sample sequence, not the vertices. Each half can
    // move independently but both traverse identical segments at rest.
    const v=(j-jMid)/(jTop-jMid)
    const angle=atan2(v,U(i)/us[iMax])
    const u=i===0?0:cos(angle)*(1-.20*abs(v)*cos(angle)**6),t=yAt(u,v>=0)/p.height
    ref.push([U(i),ts[j],grid(i,j)])
    rim.push([r*u/width(t,p),t])
   }
   for(let j=jBot;j<jTop;j++)addRef(iMax,j)
   for(let i=iMax;i>-iMax;i--)addRef(i,jTop)
   for(let j=jTop;j>jBot;j--)addRef(-iMax,j)
   for(let i=-iMax;i<iMax;i++)addRef(i,jBot)
   let last
   const n=17,l=rim.length
   const jawLine=p.lipTrace?lipLine(p):null
   if(p.lipTrace){
    const {rows}=jawLine
    for(let i=0;i<l;i++){
     const j=(i-(jMid-jBot)+l)%l
     const [x,y]=j<=54?rows[0][54-j]:rows[1][j-54]
     rim[i]=[x/width(y/p.height,p),y/p.height]
    }
   }
   const loops=seq(n+1,i=>rim.map(([x,t],k)=>{
    const f=i/n,e=f*(.49+.51*f)
    return [lerp(x,ref[k][0],e),lerp(t,ref[k][1],e)]
   }))
   // Relax interior rows in the surface chart. The edit never shortens
   // the lip, detaches the outer seam or changes cheek projection.
   for(let step=0;step<30;step++){
    const row=loops.map(l=>l.map(v=>v.slice()))
    for(let k=1;k<n;k++)for(let i=0;i<l;i++)for(let d=0;d<2;d++){
     const a=row[k][(i+l-1)%l][d]+row[k][(i+1)%l][d]
     const b=row[k-1][i][d]+row[k+1][i][d]
     loops[k][i][d]=.20*row[k][i][d]+.22*a+.18*b
    }
   }
   // A narrow slit needs a rounded return in the surrounding rings.
   // Let the first rows fan out normally from the lips before following
   // the cheek grid, which can have its midpoint far below the corner.
   for(let k=1;k<n;k++){
    const fade=smoother(11,2,k)
    if(!fade)continue
    for(let i=0;i<l;i++){
     const w=((i-(jMid-jBot)+l+l/4)%(l/2))-l/4
     const side=i<jMid-jBot+l/4||i>=jMid-jBot+3*l/4?1:-1
     const a=side*w
     const [u,t]=rim[i],x=u*width(t,p)
     let theta=(1.36-.89*smoother(.012,.47,h/r))*Math.tanh(a/(1.07+.353*k))
     if(p.lipTrace&&h<.14*r&&abs(a)<11){
      // Turn the corner fan with the contact tangent of a sloped slit.
      const id=side>0?11:65,[u0,t0]=rim[id],[u1,t1]=rim[id-2],[u2,t2]=rim[id+2]
      const slope=atan2((t0-.5*(t1+t2))*p.height,side*(u0*width(t0,p)-.5*(u1*width(t1,p)+u2*width(t2,p))))
      theta+=slope*smoother(.14,0,h/r)*smoother(11,2,abs(a))*smoother(9,2,k)
     }
     const y=t+.006*k*sin(theta)/p.height
     const v=(x+side*.0055*k*cos(theta))/width(y,p)
     const f=fade*smoother(16,3,abs(a))
     loops[k][i]=[lerp(loops[k][i][0],v,f),lerp(loops[k][i][1],y,f)]
    }
   }
   // Redistribute the existing annulus from both edges of the aperture.
   // Reserve three samples for each crest before easing back to the face.
   if(p.lipTrace){
    const step=min(.0047,p.mouth*.022)
    for(let i=0;i<l;i++){
     const j=(i-jMid+jBot+l)%l,side=j<54?1:-1
     const [u,t]=rim[i],x=u*width(t,p)
     const q=abs(x-p.lipShift)/r
     for(let k=1;k<10;k++){
      const a=smoother(1,.66,q)*smoother(10,3,k)*smoother(.19,.075,h)
      const dy=side*step*k*(1-.22*q*q)
      const yy=t+dy/p.height
      loops[k][i]=[lerp(loops[k][i][0],x/width(yy,p),a),lerp(loops[k][i][1],yy,a)]
     }
    }
   }
   // Project any concave cell onto positive signed areas in image space.
   // Both the oral seam and the outer facial row remain fixed.
   const projected=loops.map((row,k)=>row.map(([u,t])=>[u*width(t,p),t,(k===0||k===n)?0:1]))
   // A linear morph gives every projected triangle a quadratic signed
   // area. Check the exact minimum between poses and move only the free
   // rows, keeping the mouth opening and outer cheek boundary fixed.
   if(morphFrom){
    const rest=morphFrom.objs[0].v,base=g.v.length
    projected.forEach((row,k)=>row.forEach((v,i)=>{
     const q=rest[k===n?ref[i][2]:base+k*l+i]
     v.push(q[0],q[1]/p.height)
    }))
   }
   // A closed slit has a full turn at either end. Fan only the
   // four incident cells there, using the same diagonals for all poses.
   const fan=i=>i% (l/2)===jMid-jBot?1:i%(l/2)===jMid-jBot-1?-1:0
   const neighbors=[]
   for(let k=0;k<n;k++)for(let i=0;i<l;i++){
    const j=(i+1)%l,a=projected[k],b=projected[k+1]
    neighbors.push([a[i],b[i],b[j],a[j]])
   }
   const want=.0000027-.0000021*smoother(.37,.52,p.mouth)*smoother(.08,.24,h)
   const free=(a,b,c)=>{
    let x=b[0]-a[0],y=b[1]-a[1],u=c[0]-a[0],v=c[1]-a[1],area=x*v-u*y
    let at=1,goal=morphFrom?want*.65:want
    if(morphFrom&&area>=want*.55){
     const X=b[3]-a[3],Y=b[4]-a[4],U=c[3]-a[3],V=c[4]-a[4]
     const qa=(x-X)*(v-V)-(y-Y)*(u-U),qb=X*(v-V)+V*(x-X)-Y*(u-U)-U*(y-Y)
     if(qa<=0||qb>=0||-qb>=2*qa)return 0
     at=-qb/(2*qa)
     x=X+at*(x-X);y=Y+at*(y-Y);u=U+at*(u-U);v=V+at*(v-V)
     area=x*v-y*u
     goal=Math.min(.000001, .45*(X*V-Y*U))
    }
    if(area>=goal)return 0
    const den=a[2]*((y-v)**2+(u-x)**2)+b[2]*(u*u+v*v)+c[2]*(x*x+y*y)
    const step=(goal-area)*1.146/max(at*den,1e-17)
    a[0]+=a[2]*step*(y-v);a[1]+=a[2]*step*(u-x)
    b[0]+=b[2]*step*v;b[1]-=b[2]*step*u
    c[0]-=c[2]*step*y;c[1]+=c[2]*step*x
    return 1
   }
   let active=new Uint8Array(neighbors.length).fill(1)
   for(let k=0;k<(morphFrom?2400:1500);k++){
    let nudge=0
    for(let i=0;i<neighbors.length;i++){
     const j=k%2?neighbors.length-1-i:i
     if(!active[j])continue
     active[j]=0
     const [A,B,C,D]=neighbors[j]
     const diag=j<l?fan(j):0
      if((diag<0?0:free(A,B,C)+free(A,C,D))+(diag>0?0:free(B,C,D)+free(B,D,A))){
      nudge++
      for(let d=-1;d<=1;d++){
       let h=j+d*l
       if(h>=0&&h<neighbors.length)active[h]=active[h+(j%l===0?l-1:-1)]=active[h+(j%l===l-1?1-l:1)]=1
      }
     }
    }
    if(!nudge)break
   }
   for(let i=0;i<=n;i++){
    const f=i/n,e=f*(.49+.51*f)
    if(!i){g.lipStart=g.v.length;g.lipEnd=g.lipStart+l}
    const lane=projected[i].map(([x,t],k)=>{
     if(i===n)return ref[k][2]
     const v=xyz(abs(x)<1e-12?0:x/width(t,p),t)
     const inner=i===0?.84:i===1?.16:.086*exp(-e*15)
     const pigment=mix(faceColor(v,p,palette),i===0?[.42,.113,.152]:[.764,.295,.34],inner)
     if(p.lipTrace&&i>0){
      const x=v[0],s=abs(x-p.lipShift)/r
      if(s<1){
       const rise=v[1]-jawLine.roll(x,0),drop=jawLine.roll(x,1)-v[1]
       const a=rise>drop?rise:drop
       const glow=(1-s**4)**2*gauss(a-.009,.011)
       return g.add(v,mix(pigment,[.83,.39,.415],glow*(rise>drop?.16:.12)))
      }
     }
     return g.add(v,pigment)
    })
    if(!last)oralEdge=lane.map(id=>g.v[id])
    else if(i===1){
     for(let j=0;j<l;j++){
      const k=(j+1)%l,A=last[j],B=lane[j],C=lane[k],D=last[k]
      if(fan(j)>0)g.f.push([A,B,C],[A,C,D])
      else if(fan(j)<0)g.f.push([B,C,D],[B,D,A])
      else g.f.push([A,B,C,D])
     }
    }
    else g.connect(last,lane)
    last=lane
   }
   // Recessed mouth with a curved return wall. Its circumference is
   // coincident with the opening, with a separate shaded inner material.
   // One continuous opening. The labial rims turn inward, then flare into
   // a vestibule before the two dental arches. Keep the rear cap in shadow.
   const back=add('Mouth_interior','lip')
   const cy=qTop-.5*h, radius=Math.max(.098,r),reach=.16+.49*radius
   const floorZ=Math.min(...oralEdge.map(v=>v[2]))
   const seat=Math.min(at(0,qTop),at(0,qTop-h))-.028
   // In the aperture use a bridge between the rims, never the uncut
   // skin field. Its hidden roll can protrude through a side view.
   const innerDepth=(x,y)=>{
    if(!jawLine||!p.profileLipDrop||abs(x-p.lipShift)>=r)return at(x,y)
    const a=jawLine.at(x,0),b=jawLine.at(x,1)
    if(y>=a||y<=b)return at(x,y)
    return lerp(at(x,b),at(x,a),(y-b)/(a-b))
   }
   const rear=Math.min(floorZ-.18,seat-reach-.093,at(0,cy)-.335)
   let outer
   const curve=oralEdge.map(([X,Y,Z],i)=>{
    const u=p.lipTrace?cos(TAU*(i-jMid+jBot)/l):X/r
    const up=i>=jMid-jBot&&i<=jTop-jBot+iMax*2+jTop-jMid
    const s=Math.sign(u)*Math.pow(abs(u),.86)
    const b=Math.pow(max(0,1-u*u),.32)*(up?1:-1)
    return [X,Y,Z,s,b]
   })
   for(const t of [0,.004,.009,.015,.024,.034,.047,.06,.075,.089,.10,.13,.25,.45,.70,1,1.3,1.6,1.9]){
    const ring=curve.map(([X,Y,Z,s,b])=>{
     const e=min(1,t*10),v=max(0,t-1)
     const x=lerp(X,(p.lipShift||0)+1.35*radius*s,e)*(1-v*v)
     const y=lerp(Y,cy+(.5*h+.09)*b,e)*(1-v*v)+cy*v*v
     // Increase setback with depth to separate adjacent wall rings at a tilted slit.
     const inset=jawLine?.006+.010*e:.012+.002*e
     const z=t===0?Z:lerp(innerDepth(x,y)-inset,rear+.063,clamp((t-.10)/.9,0,1))-.063*v
     return back.add([x,y,z],mix([.413,.135,.18],[.274,.061,.099],smoother(0,1,t)))
    })
    if(outer)back.connect(ring,outer)
    outer=ring
   }
   back.center(outer,back.add([0,cy,rear],[.158,.027,.047]))
   const exposed=smoother(.013,.068,h)
   for(const sign of [1,-1]){
    const tooth=add(sign>0?'Upper_enamel':'Lower_enamel','lip')
    const rad=radius*(sign>0?.953:.881)
    const show=sign>0?p.toothShow:p.lowerShow
    let prev
    // Rounded edge, one continuous U per row. The back tips curl into shadow.
    for(const [e,b] of [[0,.14],[.72,0],[.93,.05],[1,.30],[.993,.76],[.92,1],[.05,1.1]]){
     const line=seq(41,i=>{
      const t=(i-20)*1.57/20,c=cos(t),s=sin(t)
      const x=(p.lipShift||0)+(rad-.013*b)*s
      const edge=(sign>0?qTop:qTop-h)-sign*(show*exposed*h*(.52+.48*c)-.005+.0011*cos(8*t)) +p.smile*.62*s*s
      const visible=sign>0&&(p.toothPeek||0)>0?min(.99*h,p.toothPeek*h)*smoother(.14,.046,h)*smoother(.95,.48,abs(s)):0
      // Expose the biting edge without dragging the hidden root down with it.
      const meet=sign<0&&p.toothPeek>0?.082*h*p.toothPeek*smoother(.14,.046,h)*smoother(.77,.35,abs(s)):0
      const y=edge-visible+meet+sign*(1-e)*(.045+visible)+(jawLine?.8*(jawLine.roll(x,sign>0?0:1)-(sign>0?qTop:qTop-h))*smoother(1,.45,abs(s)):0)
      const z0=seat-(sign<0?.013:0)-reach*(1-c)-.015*c*b
      // The depth over a lower incisor can recede between its two ends
      // when the lip cut sits below the front rim. Seat the whole strip behind it.
      let z=min(z0,innerDepth(x,y)-.025-.011*b)
      if(sign<0&&p.profileLipDrop&&jawLine){
       for(let k=1;k<6;k++)z=min(z,at(x,y+.045*(e-k/6))-.032-.011*b)
      }
      const shade=(sign<0?.13:0)+.58*(1-c)+.14*b+.16*(1-e)
      return tooth.add([x,y,z],mix([1,.976,.965],[.508,.263,.327],shade))
     })
     if(prev)tooth.connect(line,prev,sign>0,false)
     prev=line
    }
   }
   const tongue=add('Tongue','lip')
   const tall=p.lipTrace?smoother(.04,.30,h):0
   const tongueBase=qTop-h-.015+.039*exposed+p.tongueLift*h-tall*(.145*h+.014)-(p.lipTrace?.043*exposed*smoother(.185,.045,h):0)
   const offset=p.lipShift||0
   let prev
   for(let i=0;i<=24;i++){
    const t=i/24,w=.04+.96*sin(PI*(.007+.986*t))**.48
    const loop=seq(32,k=>{
     const a=2*PI*k/32,x=offset+(.637+.166*tall)*radius*w*cos(a)
     const z=seat-.069-(reach-.019)*t
     const y=tongueBase-.046*t+(.026+(.135+.098*tall)*h)*w*sin(a)-(p.lipTrace?(.003+.016*tall)*w*gauss(x-offset,.026)*max(0,sin(a)):.003*w*gauss(x,.016))
     return tongue.add([x,y,z],mix([.24,.047,.074],mix([.58,.15,.216],[1,.543,.571],(.55+.43*sin(a))*(1-.72*t)),exposed))
    })
    if(prev)tongue.connect(prev,loop)
    else tongue.center(loop,tongue.add([offset,tongueBase,seat-.068],[.85,.341,.432]))
    prev=loop
   }
   tongue.center(prev,tongue.add([offset,p.lipTrace?tongueBase-.046:qTop-h-.061+.039*exposed+p.tongueLift*h,seat-.051-reach],[.58,.16,.21]),true)
  }

  const rims=[]
  const orbit=orbitFor.get(p)
  for(const s of [-1,1]){
   const suffix=s>0?'_L':'_R',ref=[]
   const jmid=(j0+j1)/2
   function put(i,j){ref.push([us[i],ts[j],grid(i*s,j)])}
   for(let j=jmid;j<j1;j++)put(i1,j)
   for(let i=i1;i>i0;i--)put(i,j1)
   for(let j=j1;j>j0;j--)put(i0,j)
   for(let i=i0;i<i1;i++)put(i,j0)
   for(let j=j0;j<jmid;j++)put(i1,j)
   const count=ref.length,rings=9
   const chart=orbit.chart
   const ps=chart.map((lane,k)=>k===rings?ref.map(r=>r[2]):lane.map(([x,start,end])=>{
    const y=lerp(start,end,p.blink/.98)
    const q=[s*x,y,at(x,y)]
    return g.add(q,faceColor(q,p,palette))
   }))
   for(let k=1;k<=rings;k++)g.connect(ps[k-1],ps[k],s<0)
   const rim=ps[0].map(k=>g.v[k])
   rims.push(rim)
   // A folded white backing returns behind the eyelid. Its first row is exactly
   // the edge of the skin, including both canthi. Iris and lid motion are separate.
   const white=add('Sclera'+suffix,'white',s)
   const deep=(x,y)=>a.iz-p.basin-(x-ix)*tan(p.yawI*rad)+(y-iy)*tan(p.leanI*rad)
   // Keep the sides in the same x lanes during the turn behind the lid.
   // Only widen the side where a displaced iris actually needs extra room.
   const outer=max(cx+.5*p.eyeW,ix+1.135*rx),inner=min(cx-.5*p.eyeW,ix-1.135*rx)
   const bx=.5*(outer+inner),by=iy
   const bw=.5*(outer-inner),bh=max(.53*p.eyeH,ry*1.135)
   let prev
   // Project each ring in the same monotone horizontal coordinate. On its
   // way to the cup, the curtain first clears the eyelid, then the limbus.
   for(const [blend,rho,b,shade] of [[-1,1,0,.24],[-1,1,.225,.155],[-.58,1,.352,.10],
     [0,1,.463,.075],[.29,1,.649,.05],[.63,1,.83,.025],[1,1,1,.014],[1,1,1.49,0],
     [1,1,2,0],[1,.59,2,0]]){
    const row=rim.map((v,i)=>{
     const angle=TAU*i/count,h=cos(angle),k=sin(angle)
     const rest=a.rim(h,k<0?-1:1,0)
     // Let the far ends of the cup retain a little of the canthus tilt.
     // This keeps neighboring lanes apart when a tall aperture is tilted.
     const a0=(bx+bw*h-ix)/(1.079*rx)
     const padding=1.079*ry*sqrt(max(0,1-a0*a0))
     const shoulder=bh*abs(k)
     const toward=p.corner+.5*p.slant*(h>0?1:-1)-by
     const space=max(0,shoulder-padding)+abs(toward)*smoother(1,1.05,abs(a0))
     const bias=clamp(toward*smoother(.5,1,abs(h)),-space,space)
     let x=lerp(v[0]*s,bx+bw*rho*h,max(0,blend)),y=blend<=0?lerp(rest[1],v[1],-blend):lerp(rest[1],by+rho*(bh*k+bias*min(1,2-b)),blend)
     let z=v[2]
     if(b>0){
      const skin=at(x,y),room=skin-iris(x,y)
      const level=skin-min(.064,room*.525+.016*smooth(1.079,1.30,hypot((x-ix)/rx,(y-iy)/ry)))*min(1,b)
      const back=min(skin-.096,deep(x,y))
      z=b<=1?level:lerp(level,back,b-1)
     }
     const shadow=shade+.43*smooth(.02,p.eyeH*.46,y)
     const col=palette===8?mix([.926,.899,.914],[.377,.456,.586],.135+shade*.526+.374*smooth(-.114,p.eyeH*.371,y)+.052*smooth(.36,.75,x)):mix([1,.996,.989],[.545,.458,.638],shadow)
     return white.add([x*s,y,z],col)
    })
    if(prev)white.connect(row,prev,s<0)
    prev=row
   }
   white.center(prev,white.add([bx*s,by,deep(bx,by)],palette===8?[.872,.85,.887]:[1,.996,.989]),s<0)
   // Iris, limbal band, pupil and catchlights use independent surface patches.
   const colors=[[[.18,.119,.32],[.52,.383,.816],[.956,.789,1]],[[.073,.187,.231],[.158,.574,.505],[.831,.962,.607]],[[.217,.055,.123],[.788,.155,.23],[1,.812,.636]],
    [[.296,.146,.275],[.83,.467,.669],[1,.874,.908]],
    [[.105,.09,.214],[.332,.297,.63],[.464,.872,.971]],
    [[.103,.182,.338],[.28,.598,.889],[1,.913,.692]],
    [[.27,.105,.099],[.90,.479,.153],[1,.852,.408]],
    [[.036,.029,.052],[.146,.133,.209],[.544,.484,.638]]][palette%8]
   const ink=[.126,.071,.132],optical=add('Iris'+suffix,'iris',s)
   function disc(obj,cent,rx,ry,angle,n,radii,dz,color){
    const one=(r,t)=>{
     const w=obj.group==='pupil'?(p.pupilWidth??1)*lerp(1,.105+.895*abs(cos(t)),p.pupilTaper??0):1
     // A diamond has a linear boundary in normalized iris coordinates.
     const gem=obj.group==='pupil'?p.diamond||0:0
     const unit=1/(abs(cos(t))+abs(sin(t)))
     let x=rx*r*cos(t)*lerp(w,(p.pupilWidth??1)*unit,gem),y=ry*r*sin(t)*lerp(1,unit,gem),X=cent[0]+x*cos(angle)-y*sin(angle),Y=cent[1]+y*cos(angle)+x*sin(angle)
     return obj.add([s*X,Y,iris(X,Y)+dz],color(r,t))
    }
    const mid=one(0,0)
    let last
    for(let k=0;k<radii.length;k++){
     let row=seq(n,j=>one(radii[k],j*TAU/n))
     if(k===0)obj.center(row,mid,s<0)
     else obj.connect(last,row,s<0)
     last=row
    }
   }
   // A layered warm enamel iris. Every tone and glint is defined on
   // the optical coordinates and moves with the iris, not the eyelid.
   if(palette===13){
    const glow=p.irisGlow??1
    disc(optical,[ix,iy],rx,ry,0,88,[.18,.28,.34,.41,.49,.55,.64,.73,.81,.87,.91,.956,.986,1],0,(r,t)=>{
     const x=r*cos(t),y=-r*sin(t)
     const rays=.065*cos(19*t)*gauss(r-.62,.25)
     let c=mix([.168,.046,.063],[.934,.411,.045],smooth(-.33,.24,y+rays))
     c=mix(c,[1,.829,.146],glow*smooth(.03,.58,y+rays))
     c=mix(c,[1,.964,.505],glow*gauss(x,.47)*gauss(y-.62,.21))
     c=mix(c,[.606,.183,.015],.54*gauss(r-.52,.032))
     return mix(c,[.208,.066,.032],smooth(.846,.987,r))
    })
    optical.uv=optical.v.map(v=>[clamp(.5+(v[0]*s-ix)/(2*rx),0,1),clamp(.5+(v[1]-iy)/(2*ry),0,1)])
    disc(add('Pupil'+suffix,'pupil',s),[ix,iy],rx*p.pupil,ry*p.pupil,0,44,[.4,.78,1],.005,(r,t)=>mix([.134,.037,.038],[.426,.125,.024],smooth(-.25,.73,-r*sin(t))))
    const spark=add('Catchlight'+suffix,'glint',s)
    disc(spark,[ix,iy-.037*ry],rx*.063,rx*.061,0,24,[.75,1],.010,()=>[1,.963,.76])
    disc(spark,[ix-s*.54*rx,iy-.342*ry],rx*.154,rx*.051,-.61*s,24,[.53,1],.009,r=>mix([1,1,.916],[1,.797,.318],r*r))
    disc(spark,[ix+s*.555*rx,iy-.442*ry],rx*.083,rx*.038,.58*s,20,[.6,1],.009,()=>[1,.934,.409])
   }else if(palette===12){
    const glow=p.irisGlow??0
    disc(optical,[ix,iy],rx,ry,0,88,[.18,.29,.37,.46,.53,.60,.69,.735,.78,.85,.90,.95,.985,1],0,(r,t)=>{
     const x=r*cos(t),y=-r*sin(t)
     const rays=(.084*cos(17*t)+.049*sin(27*t))*gauss(r-.65,.21)
     let c=mix([.014,.027,.124],[.247,.395,.728],smooth(-.51,.28,y+rays))
     c=mix(c,[.018,.155,.23],.79*gauss(r-.38,.11))
     c=mix(c,[.076,.73,.89],glow*smooth(.03,.69,y+rays))
     c=mix(c,[.72,1,1],glow*gauss(x,.52)*smooth(.24,.62,y+.55*rays))
     c=mix(c,[.61,.86,1],glow*.7*gauss(r-.68,.158)*pow(max(0,cos(13*t+.6)),10)*smooth(.12,.55,y))
     const edge=mix([.012,.012,.055],[.055,.201,.235],smooth(0,.81,y))
     return mix(c,edge,smooth(.84,.97,r)*(1-.72*gauss(x,.54)*smooth(.43,.92,y)))
    })
    optical.uv=optical.v.map(v=>[clamp(.5+(v[0]*s-ix)/(2*rx),0,1),clamp(.5+(v[1]-iy)/(2*ry),0,1)])
    disc(add('Pupil'+suffix,'pupil',s),[ix,iy],rx*p.pupil,ry*p.pupil,0,44,[.34,.67,.9,1],.004,(r,t)=>mix([.013,.021,.067],[.026,.092,.163],.54*(1-r)))
    const spark=add('Catchlight'+suffix,'glint',s)
    disc(spark,[ix-s*.291*rx,iy+.324*ry],rx*.216,rx*.112,-.68*s,28,[.58,.88,1],.010,r=>mix([1,1,1],[.49,.828,1],r**3))
    disc(spark,[ix-s*.09*rx,iy+.19*ry],rx*.093,rx*.09,0,20,[.62,1],.009,r=>mix([.71,.962,1],[.28,.59,.86],r*r))
    disc(spark,[ix+s*.747*rx,iy-.18*ry],rx*.081,rx*.081,.79,4,[.6,1],.007,()=>[.82,1,1])
   }else if(palette===11){
    const edge=[.197,.095,.212],ring=p.irisBand||0
    disc(optical,[ix,iy],rx,ry,0,80,[.16,.34,.48,.545,.578,.596,.608,.635,.658,.679,.79,.86,.90,.926,.96,.987,1],0,(r,t)=>{
     let c=mix([.456,.244,.493],[.852,.591,.806],smooth(.58,-.53,r*sin(t)))
     c=mix(c,[.343,.135,.333],ring*(.96*gauss(r-.602,.017)+.78*gauss(r-.659,.012)))
     c=mix(c,[.395,.183,.36],.34*gauss(r-.881,.014))
     return mix(c,edge,smooth(.91,.998,r))
    })
    optical.uv=optical.v.map(v=>[clamp(.5+(v[0]*s-ix)/(2*rx),0,1),clamp(.5+(v[1]-iy)/(2*ry),0,1)])
    disc(add('Pupil'+suffix,'pupil',s),[ix,iy],rx*p.pupil,ry*p.pupil,0,48,[.27,.53,.72,.845,.94,1],.004,
     (r,t)=>mix([.483,.246,.463],[.126,.062,.155],smooth(.09,.934,r)))
    disc(add('Catchlight'+suffix,'glint',s),[ix+s*.84*rx,iy+.128*ry],rx*.059,ry*.038,.18*s,16,[.62,1],.008,r=>mix([1,.928,.988],[.855,.757,.897],r*r))
   }else if(palette===10){
    const edge=[.169,.118,.194],navy=[.167,.143,.24],sky=[.486,.777,.865],peach=[1,.786,.641]
    disc(optical,[ix,iy],rx,ry,0,88,[.16,.28,.36,.404,.47,.55,.64,.72,.80,.86,.91,.94,.98,1],0,(r,t)=>{
     const v=-sin(t)*r,u=cos(t)*r
     const ray=.093*sin(17*t+.6)+.077*cos(31*t)+.057*sin(9*t)
     const f=gauss(r-.689,.175)*smooth(-.54,.15,v)
     let c=mix(navy,sky,smooth(-.6,.38,v+ray*f))
     c=mix(c,[.679,.488,.703],.49*gauss(r-.553,.095)*smooth(-.48,.38,v))
     c=mix(c,[.287,.218,.396],.69*smooth(.503,.314,r))
     c=mix(c,peach,smooth(.20,.91,v+ray*f)*gauss(u,.53))
     c=mix(c,[.969,.696,.729],.68*f*pow(max(0,cos(t*12+.6)),8))
     return mix(c,edge,smooth(.84,1,r)*.95)
    })
    optical.uv=optical.v.map(v=>[clamp(.5+(v[0]*s-ix)/(2*rx),0,1),clamp(.5+(v[1]-iy)/(2*ry),0,1)])
    disc(add('Pupil'+suffix,'pupil',s),[ix,iy],rx*p.pupil,ry*p.pupil,0,44,[.35,.67,.79,.845,.94,1],.004,
     (r,t)=>mix(mix([1,.844,.72],[.907,.569,.526],.61*r),edge,smooth(.76,.97,r)))
    const glow=add('Catchlight'+suffix,'glint',s)
    disc(glow,[ix+s*.28*rx,iy+.54*ry],rx*.144,rx*.119,-.65*s,28,[.44,.82,1],.010,r=>mix([1,.997,1],[.883,.877,.956],r*r))
    disc(glow,[ix+s*.484*rx,iy+.437*ry],rx*.049,rx*.045,0,16,[.64,1],.009,()=>[1,.967,.975])
   }else if(palette===9){
    const coal=[.038,.049,.068]
    disc(optical,[ix,iy],rx,ry,0,64,[.18,.36,.49,.63,.72,.80,.856,.92,.974,1],0,(r,t)=>{
     const h=r*sin(t)
     let c=mix([.044,.087,.12],[.16,.747,.79],smooth(.66,-.68,h))
     c=mix(c,[.51,.949,.945],.63*gauss(h+.62,.205))
     return mix(c,coal,smooth(.756,.97,r)*.94)
    })
    optical.uv=optical.v.map(v=>[clamp(.5+(v[0]*s-ix)/(2*rx),0,1),clamp(.5+(v[1]-iy)/(2*ry),0,1)])
    disc(add('Pupil'+suffix,'pupil',s),[ix,iy],rx*p.pupil,ry*p.pupil,0,40,[.35,.7,.95,1],.004,()=>coal)
    disc(add('Catchlight'+suffix,'glint',s),[ix+s*.325*rx,iy+.37*ry],rx*.18,rx*.21,0,32,[.52,.88,1],.009,r=>mix([1,1,1],[.68,.925,.991],smooth(.70,1,r)))
   }else if(palette===8){
    const shades={
     top:[.192,.088,.167],haze:[.348,.148,.24],band:[.809,.329,.341],
     core:[.879,.744,.387],edge:[.157,.044,.111],deep:[.197,.059,.121]
    }
    disc(optical,[ix,iy],rx,ry,0,96,[.125,.207,.269,.307,.343,.371,.398,.427,.45,.468,.485,.505,.521,.54,.56,.59,.64,.697,.738,.78,.824,.858,.887,.905,.921,.936,.957,.976,1],0,(r,t)=>{
     const u=r*cos(t),d=-sin(t)*r,ax=abs(u)
     const sep=hypot((u+.036)/.454,(d-.015)/.516)
     const ember=gauss(d-.18,.37)*gauss(abs(u)-.54,.247)
     let rgb=mix(shades.top,shades.haze,.37+.46*ember+.17*gauss(d+.34,.28))
     const ray=.044*cos(19*t+.7)+.035*sin(34*t)+.046*cos(11*t-.22)
     const field=d-.167*smooth(.48,.82,ax)+1.245*ray*gauss(d-.167,.188)
     const blush=smooth(.044,.262,field+.043)*(1-smooth(.71,.966,r)*.41)
     rgb=mix(rgb,shades.band,blush)
     const gold=gauss(u,.402)*gauss(d-.704,.232)*1.21
     rgb=mix(rgb,shades.core,clamp(gold,.0,1))
     // The crescent has two gently separated arcs instead of a hard disk.
     rgb=mix(rgb,[1,.724,.557],smooth(.035,.22,d)*gauss(sep-.897,.11)*.93)
     const arch=smooth(.112,.28,d)*gauss(sep-.996,.042)
     rgb=mix(rgb,[.214,.041,.082],arch*(1-.91*gauss(u+.036,.102))*.98)
     const fleck=(gauss(ax-.499,.035)*gauss(d-.26,.024)+gauss(ax-.544,.025)*gauss(d-.139,.034))*gauss(r-.543,.268)
     rgb=mix(rgb,[.18,.021,.076],.87*fleck)
     rgb=mix(rgb,[1,.759,.54],gauss(sep-1.089,.04)*smooth(.26,.43,d)*.54)
     rgb=mix(rgb,[1,.755,.494],smooth(.425,.58,d)*gauss(r-.841,.046)*.48)
     rgb=mix(rgb,shades.edge,smooth(.904,.967,r)*.99)
     rgb=mix(rgb,[.361,.123,.098],smooth(.061,.95,d)*smooth(.927,.985,r)*.76)
     return rgb
    })
    optical.uv=optical.v.map(v=>[clamp(.5+(v[0]*s-ix)/(2*rx),0,1),clamp(.5+(v[1]-iy)/(2*ry),0,1)])
    const pupil=add('Pupil'+suffix,'pupil',s),pcx=ix-.053*rx,pcy=iy-.019*ry
    disc(pupil,[pcx,pcy],rx*p.pupil*.88,ry*p.pupil,0,64,[.17,.36,.49,.65,.75,.827,.87,.915,.967,1],.0037,(r,t)=>{
     let c=mix(shades.deep,[.429,.178,.29],.33+.54*smooth(0,.83,-r*sin(t)))
     c=mix(c,[.131,.047,.107],smooth(.67,.91,r)*.97)
     return mix(c,[.464,.172,.272],smooth(.95,1,r)*.38)
    })
    const glow=add('Catchlight'+suffix,'glint',s)
    const spot=(u,v,r,h,roll,z,core,border,n=32)=>{
     disc(glow,[ix+s*u*rx,iy+v*ry],rx*r,ry*h,s*roll,n,[.50,.773,.935,1],z,(rad,t)=>mix(core,border,smooth(.59,1,rad)))
    }
    spot(-.704,.203,.268,.168,.086,.0125,[.917,.862,.929],[.803,.728,.804])
    spot(-.075,.704,.144,.081,-.087,.0106,[.94,.805,.493],[.632,.368,.14],26)
    spot(-.009,.429,.116,.087,.008,.009,[.913,.495,.618],[.634,.258,.413],24)
    spot(.474,.502,.062,.051,-.1,.009,[1,.861,.709],[.886,.597,.53],18)
    spot(-.694,-.588,.102,.06,.052,.0102,[1,.964,.994],[.928,.759,.848],20)
    const glowArc=(fn,n,z,center,edge)=>{
     let last
     for(let i=0;i<=n;i++){
      const t=i/n,[u,v,dx,dy]=fn(t)
      const row=[-1,0,1].map(d=>{
       const x=ix+s*rx*(u+d*dx),y=iy+ry*(v+d*dy)
       return glow.add([s*x,y,iris(x,y)+z],d?edge:center)
      })
      if(last){
       const [A,B,C]=[last[0],row[0],row[1]].map(i=>glow.v[i])
       const rev=(B[0]-A[0])*(C[1]-A[1])-(C[0]-A[0])*(B[1]-A[1])<0
       for(let j=0;j<2;j++)glow.quad(last[j],row[j],row[j+1],last[j+1],rev)
      }
      last=row
     }
    }
    glowArc(t=>[.445+.563*t,.256-.111*t-.12*t*t,0,.002+.031*pow(sin(PI*t),.63)],28,.0095,[1,.975,.999],[.944,.79,.909])
    // Forked central highlight, placed in the pupil's frame.
    const sc=p.pupil/.405
    const inner=[.964,.901,.723],edge=[.87,.653,.427]
    for(const side of [-1,1])glowArc(t=>[-s*.053+side*sc*(.034+.104*t),(-.071+.213*t)*sc-.01,sc*(.012+.024*pow(sin(PI*t),.52)),0],14,.0085,inner,edge)
    spot(-s*.053,-.019-.095*sc,.135*sc,.120*sc,0,.0112,inner,edge,28)
   }else{
   disc(optical,[ix,iy],rx,ry,0,64,[.17,.31,.43,.52,.63,.74,.825,.885,.936,.96,1],0,(r,t)=>{
    const v=.5+.5*sin(t)*r
    const ray=.054*(sin(26*t)+sin(15*t+.5))*sin(PI*r)
    let col=mix(colors[0],colors[1],clamp((1-v)*1.34+ray,0,1))
    col=mix(col,colors[2],smooth(.52,.095,v)*.93)
    col=mix(col,colors[0],.85*smooth(.42,.86,v))
    col=mix(col,ink,smooth(.85,.958,r)*.95)
    return col
   })
   optical.uv=optical.v.map(v=>[clamp(.5+(v[0]*s-ix)/(2*rx),0,1),clamp(.5+(v[1]-iy)/(2*ry),0,1)])
   const pupil=add('Pupil'+suffix,'pupil',s)
   disc(pupil,[ix,iy],rx*p.pupil*.85,ry*p.pupil,0,40,[.28,.55,.80,.92,1],.0038,
    (r,t)=>mix(ink,colors[1],.24*(1-r)*(.8-.40*sin(t)*r)))
   const glow=add('Catchlight'+suffix,'glint',s)
   let sy=min(iy+ry*.255,p.eyeH*.285)
   disc(glow,[ix-s*.415*rx,sy],rx*.173,rx*.195,-s*.61,24,[.54,1],.0102,()=>[1,1,1])
   disc(glow,[ix+s*.53*rx,max(iy-ry*.288,-p.eyeH*.295)],rx*.08,rx*.10,0,16,[.60,1],.009,()=>[1,.984,1])
   disc(glow,[ix+s*.12*rx,max(iy-ry*.49,-p.eyeH*.39)],rx*.20,rx*.06,.02*s,20,[.47,1],.0081,()=>mix(colors[2],[1,.998,1],.29))
   }
   function band(obj,fn,n,col,z=.008,last=null){
    for(let i=last?1:0;i<=n;i++){
     const [X,Y,x,y]=fn(i/n)
     // The chord between the edges of a wide lash may cut through a
     // convex cheek. Sample the same depth field across that chord.
     const first=at(X,Y),lastZ=at(x,y),rgb=typeof col==='function'?col(i/n):col
     let pad=z+.003*smooth(.045,.077,abs(y-Y))
     if(abs(y-Y)>.023){
      for(const t of [.125,.25,.375,.5,.625,.75,.875]){
       const sag=at(lerp(X,x,t),lerp(Y,y,t))-lerp(first,lastZ,t)
       pad=max(pad,sag+.005)
      }
     }
     let pair=[obj.add([X*s,Y,first+pad],rgb),obj.add([x*s,y,lastZ+pad],rgb)]
     if(last){
      let l=obj.v[last[0]],t=obj.v[pair[0]],r=obj.v[last[1]]
      obj.quad(last[0],pair[0],pair[1],last[1],(t[0]-l[0])*(r[1]-l[1])-(r[0]-l[0])*(t[1]-l[1])<0)
     }
     last=pair
    }
    return last
   }
   const lash=add('Lashes'+suffix,'ink',s)
    function ribbon(obj,fn,n,strips,col,z){
     let prev
     for(let i=0;i<=n;i++){
      const t=i/n,[X,Y,x,y]=fn(t)
      const lane=seq(strips+1,k=>{
       const u=k/strips,xx=lerp(X,x,u),yy=lerp(Y,y,u)
       return obj.add([s*xx,yy,at(xx,yy)+z],col(t,u))
      })
      if(prev){
       let l=obj.v[prev[0]],f=obj.v[lane[0]],r=obj.v[prev[strips]]
       obj.connect(lane,prev,(f[0]-l[0])*(r[1]-l[1])-(r[0]-l[0])*(f[1]-l[1])>0,false)
      }
      prev=lane
     }
    }
   function eyebrows(b){
    if(p.browBulk>0){
    // The eyebrow is a short, bevel-shaded wedge. Both ends narrow
    // together, independently of the shallow line on the eyelid.
    ribbon(b,t=>{
     const a=PI*t,q=-cos(a),x=cx+p.browOffset+.5*p.browSpan*q
     const y=p.browY+p.browArch*(1-q*q)*.225+.5*p.browTilt*q
     const h=p.browBulk*pow(sin(a),.858)*(1-.122*q)+.00053
     const base=y+p.browBulk*(.48-.16*q-.092*q*q)
     return [x,base-.5*h,x,base+.5*h]
    },40,7,(t,u)=>palette===13?mix([.113,.067,.096],[.282,.212,.263],sin(PI*u)):palette===12?mix([.149,.123,.19],[.295,.282,.395],sin(PI*u)*.82):palette===10?mix([.481,.228,.264],[.836,.457,.544],.83*sin(PI*u)):palette===9?mix([.502,.319,.136],[.944,.816,.409],sin(PI*u)*.87):mix([.460,.537,.751],[.191,.274,.494],.623*u+.248*smooth(.09,.76,t)),.009)
    }else{
   band(b,t=>{
    const q=2*t-1,x=cx+q*p.eyeW*(palette===11?.53:.56),y=p.browY+q*p.browTilt*.5+p.browArch*(1-q*q)
    return [x,y,x,y+.001+(palette===11?.032:.020)*pow(sin(PI*t),.7)*(1.36-.77*t)]
   },36,t=>palette===11?mix([.664,.49,.55],[.966,.935,.98],.89*sin(PI*t)):mix([.282,.19,.31],[.453,.317,.43],t),.0085)
    }
   }
    const lashInk=palette===13?[.138,.037,.061]:palette===12?[.044,.029,.089]:palette===11?[.169,.097,.163]:palette===10?[.198,.093,.112]:[.192,.106,.164]
    const section=(p.lashPreset?buildPresetLash:buildLash)(lash,s,p,a,lashInk)
    const b=add('Brows'+suffix,'ink',s)
    eyebrows(b)
    band(b,t=>{
     const u=.12+.71*t,v=section(u),h=v.y+v.h+.012+p.foldGap*sin(PI*t)*.58
     return [v.x,h,v.x,h+.0004+.005*sin(PI*t)]
    },28,[.61,.31,.32],.014)
   // The orbital crease sits on the upper socket, independent of lid closure.
   if(p.orbitFold)band(b,t=>{
    const q=-.903+1.677*t,x=cx+.5*p.eyeW*q
    const h=p.orbitFold-(p.orbitArch||0)*(1-t)**3.65-.043*t**3.2
    return [x,h,x,h+.00038+.009*sin(t*PI)]
   },36,[.51,.235,.259],.017)

  }
  // Continue the jaw *past* its frontal silhouette. Carry each lateral
  // edge down the underside toward the rear cut. The two arcs share the
  // middle strip and are tangent to the visible face at the old boundary.
  if(p.ears||Object.hasOwn(p,'profileArc')){
   const rim=seq(ny+1,j=>grid(nx,j)),other=seq(ny+1,j=>grid(-nx,j))
   g.foreCount=g.v.length
   g.foreFaces=g.f.length
   if(!p.ears)g.outline=[south,...rim,north,...other.reverse(),south].map(i=>g.v[i])
   if(p.ears)extendSkin(g,p,palette,grid,nx,ts,south,a)
   else {
   const roll=v=>hypot(v,.104)-.104
   const dz=g.v[south][2]+.86
   const turn=(u,v)=>(hypot(.034,roll(v)-roll(u))-.034)/(hypot(.034,roll(1))-.034)
   // Start the rear cut at the actual temple, matching its tangent before
   // easing back to the jaw plane. A fixed cut would notch the silhouette.
   const startZ=xyz(1,0)[2]
   const slope=(xyz(1,-.001)[2]-xyz(1,.001)[2])/.002
   const middle=[]
   for(const side of [1,-1]){
    let before
    for(let j=-1;j<0||ts[j]<.005;j++){
     const id=j<0?south:grid(side*nx,j)
     const [x,y,z]=g.v[id],d=j<0?1:-ts[j]
     const back=lerp(startZ+slope*d/(1+d/.048),-.86,smoother(0,.29,d))
     const u=1-(z+.86)/dz,L=max(.008*smoother(0,.12,d),z-back)*smoother(0,.04,d)
     const N=d<.004?0:max(1,Math.round(17*(1-sqrt(1-d))+.83*d))
     const row=[id]
     for(let k=1;k<=N;k++){
      if(j===-1&&side<0){row.push(middle[k]);continue}
      const s=k/N,v=u+s*L/dz
      const offset=.079*d*d*turn(u,v)
      const w=[x*(1-.485*(v-u)**2),y+p.height*offset,z-s*L]
      const ix=g.add(w,faceColor(w,p,palette))
      row.push(ix)
      if(j===-1)middle[k]=ix
     }
     if(before){
      const P=before.length-1
      for(let k=0;k<P;k++){
       const a=Math.round(k*N/P),b=Math.round((k+1)*N/P)
       const f=b===a?[before[k],before[k+1],row[a]]:[before[k],before[k+1],row[b],row[a]]
       g.f.push(side>0?f:f.reverse())
      }
     }
     before=row
    }
   }
  }

  }
  // A real cut along the connected central edges, including the fine
  // tip rows. The viewport and chart share this same clipped polyline.
  const spine=g.v.slice(0,g.foreCount||g.v.length).filter(q=>q[0]===0).sort((u,v)=>v[1]-u[1])
  const sample=y=>{
   const i=spine.findIndex(q=>q[1]<=y),A=spine[i-1],B=spine[i]
   return mix(A,B,(y-A[1])/(B[1]-A[1]))
  }
  const bottom=-.88*p.height

  if(p.lipTrace){
   // Include exact intersections even when a fitted arc straddles x=0.
   for(let i=0;i<oralEdge.length;i++){
    const a=oralEdge[i],b=oralEdge[(i+1)%oralEdge.length]
    if(a[0]*b[0]<0)spine.push(mix(a,b,a[0]/(a[0]-b[0])))
   }
   spine.sort((a,b)=>b[1]-a[1])
  }
  const sagittal=[sample(.37),...spine.filter(q=>q[1]<.37&&q[1]>bottom),sample(bottom)]
  const upper=p.lipTrace?lipLine(p).at(0,0):upperY(p)
  const lower=p.lipTrace?lipLine(p).at(0,1):upper-p.mouthGap
  const profilePaths=oralEdge?[sagittal.filter(v=>v[1]>=upper-1e-9),
   sagittal.filter(v=>v[1]<=lower+1e-9)]:[sagittal]
  return {a,p,objs,rims,palette,sagittal,profilePaths,oralEdge}
 }
 // Match the underside of either eyebrow ribbon at its local midpoint.
 function browBase(p){return p.browBulk>0?p.browArch*.225-.02*p.browBulk-.000265:(p.browArch??base.browArch)}
 function validPalette(v){return Number.isInteger(v)&&v>=0&&v<14?v:0}
 function validPreset(v){
  if(!v||typeof v!=='object'||Array.isArray(v))return false
  return Object.keys(base).slice(0,38).every(k=>Number.isFinite(v[k]))&&
   Object.keys(v).every(k=>(Object.hasOwn(base,k)||Object.hasOwn(details,k))&&Number.isFinite(v[k]))
 }
 return {lashRanges,lashProfile,branchPattern,earFrame,earShape,earKeys,earSample,earRanges,lipContact,lipLine,lipLinks,lipKeys,cornerLimit,profileKeys,profileBasis,base,bounds,browBase,details,detailBounds,limit,build,resizeEyes,eyeStyle,editorBase,blendForm,validPalette,validPreset,width,ordinate,field,surface,lids,lidParts,lidY,arcKeys,eyeKeys}
}
if(typeof module!=='undefined')module.exports=SurfaceLab




