"""Post-freeze visualization only; actual read-back GLB and camera projection."""
exec(open('experiment.py').read().split('t0=time.perf_counter()')[0])
r=json.loads((D/'actual-held-results.json').read_text());f=json.loads((D/'joint-frozen-candidates.json').read_text())
assert r['freezeSHA']==sha(D/'joint-frozen-candidates.json') and r['preregisterSHA']==sha(D/'preregister.json')
W,H=1300,860;bg='#172633';im=Image.new('RGB',(W,H),bg);dr=ImageDraw.Draw(im)
reg='/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc';bold='/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc'
font=lambda s,b=False:ImageFont.truetype(bold if b else reg,s)
ft=font(25,True);f19=font(19);f16=font(16);f17=font(17,True);f14=font(14)
dr.text((15,7),'Q2/e4 | 同一组完美轮廓，三个不同的实际三维曲面：固定相机反例',fill='white',font=ft)
dr.text((15,44),'625点 / 1,152实际三角面；原始合成曲面，非游戏资产。以下裁剪同一物理倍率、同一真实相机坐标。',fill='#bcdce9',font=f19)
dr.text((15,72),'前与斜视角中所有面均可见，却不能确定内凹 / 外凸深度；已知内部2D点身份约束是独立 oracle，不是图片自动识别。',fill='#bcdce9',font=f16)
names=['relief-A-truth','flat','relief-A-opposite','relief-A-markers-noise025'];labels=['真实凸起','平面歧义','反向凹陷','9组已知2D点 / 带噪恢复']
P=[read_glb(D/(n+'.glb'))[0]for n in names]
color=np.array([20,36,48],np.uint8)
def shade(p,a):
 dep,i,_=raster(p,a);m=i>=0;n=normals(p);n/=np.linalg.norm(n,axis=1)[:,None];light=np.array([-.45,.52,.75]);light/=np.linalg.norm(light);v=.33+.62*np.maximum(n@light,0)
 pix=np.zeros((S,S,3),np.uint8);pix[:]=color;pix[m]=np.clip(v[i[m],None]*np.array([216,224,237]),0,255).astype(np.uint8)
 return Image.fromarray(pix),dep
def depthheat(z):
 m=np.isfinite(z);pix=np.zeros((S,S,3),np.uint8);pix[:]=color
 t=np.clip(z[m]/3,-1,1);b=np.abs(t);white=np.array([224,228,232]);end=np.where(t[:,None]<0,np.array([52,125,244]),np.array([241,83,55]))
 pix[m]=(white+(end-white)*b[:,None]).astype(np.uint8);return Image.fromarray(pix)
def maskdiff(a,b):
 x=np.isfinite(a);y=np.isfinite(b);pix=np.zeros((S,S,3),np.uint8);pix[:]=color
 pix[x&y]=[100,200,162];pix[x&~y]=[246,139,39];pix[y&~x]=[178,112,220];return Image.fromarray(pix)
left=280;cw=250;hh=112;ww=210
dr.text((13,hh+4),'实际低模表面与截面',fill='white',font=f17)
dr.text((13,hh+30),'真实 50° 斜视相机 / 共同光源',fill='#bcdce9',font=f14)
dr.text((13,hh+53),'不做独立缩放、没有相机拟合',fill='#bcdce9',font=f14)
dr.text((13,hh+78),'下方截面 z 高度范围 ±3mm',fill='#bcdce9',font=f14)
for j,(p,label)in enumerate(zip(P,labels)):
 x=left+j*cw;dr.text((x+2,hh-22),label,fill='white',font=f17)
 img,_=shade(p,(50,0));im.paste(img.crop((62,58,194,198)).resize((151,160),Image.Resampling.LANCZOS),(x+44,hh+1))
 # Actual central y=0 vertex profile, common coordinate scales.
 q=p[12*N:13*N];x0=x+20;y0=hh+185;scaleX=4.;scaleZ=8.;dr.line((x0,y0,x0+200,y0),fill='#829aaa',width=1)
 dr.line([(x0+(a+25)*scaleX,y0-z*scaleZ)for a,_,z in q],fill=['#f1a66b','#d7e1ed','#76c2ec','#91ebbd'][j],width=3)
dr.text((13,hh+167),'实际中心横截面',fill='white',font=f17)
dr.text((13,hh+194),'横向50mm；纵向放大2倍',fill='#bcdce9',font=f14)
# Source vs actual candidates front depth maps. 
Y=hh+225;dr.text((13,Y+14),'真实正面深度 / 统一图例',fill='white',font=f17)
dr.text((13,Y+40),'蓝 −3mm    灰 0    红 +3mm',fill='#bcdce9',font=f14)
dr.text((13,Y+65),'凸与凹逐顶点RMS差2.299mm',fill='#bcdce9',font=f14)
dr.text((13,Y+89),'正面逐像素深度MAE 1.827mm',fill='#bcdce9',font=f14)
dr.text((13,Y+113),'但二值掩膜一模一样',fill='#9af0b9',font=f17)
for j,p in enumerate(P):
 z,_,_=raster(p,(0,0));im.paste(depthheat(z).crop((50,65,206,191)).resize((195,158),Image.Resampling.NEAREST),(left+j*cw+25,Y))
# Held mask comparisons ordinary and grazing, real candidate reprojection.
Y2=Y+172;dr.text((13,Y2+7),'持出掩膜逐像素重叠',fill='white',font=f17)
dr.text((13,Y2+33),'绿=重合，橙=源缺失，紫=多余',fill='#bcdce9',font=f14)
dr.text((13,Y2+56),'上：普通 50°；全部 XOR=0',fill='#9af0b9',font=f14)
dr.text((13,Y2+133),'下：掠射俯视82°',fill='#bcdce9',font=f14)
dr.text((13,Y2+155),'此处凸与凹出现266像素差',fill='#efb582',font=f14)
for row,a in enumerate([(50,0),(0,82)]):
 z,_,_=raster(P[0],a)
 for j,p in enumerate(P):
  w,_,_=raster(p,a);img=maskdiff(z,w);diff=int(np.sum(np.isfinite(z)^np.isfinite(w)))
  if row==0:
   box=(73,65,183,191);size=(104,112)
  else:box=(49,108,207,148);size=(158,40)
  dy=Y2+(0 if row==0 else 117)
  im.paste(img.crop(box).resize(size,Image.Resampling.NEAREST),(left+j*cw+(cw-size[0])//2,dy))
  dr.text((left+j*cw+8,dy+size[1]-17),f'XOR {diff}',font=f14,fill='white')
y=H-100
dr.line((12,y-6,W-12,y-6),fill='#597281',width=1)
dr.text((14,y),'7训练 + 6普通持出，三个预注册形状所有二值掩膜相等；实际6参数mask Jacobian rank 0，所有1,152三角面正面可见。',font=f16,fill='white')
dr.text((14,y+26),'相同7角 + 已知9点2D对应：rank 6、cond 1.00，0.25px噪声三次实际曲面RMS误差 .041/.018/.038mm。',font=f16,fill='#9af0b9')
dr.text((14,y+51),'新增±82°掠射视角可打破部分歧义（真实XOR 608/608/364），未证明可仅凭轮廓唯一反求完整6参数。无角色验收主张。',font=f16,fill='#d6e5ea')
path=D/'Q2-e4-known-shape-identifiability.jpg';im.save(path,quality=92);print(path,im.size,sha(path))
