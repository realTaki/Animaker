"""Curvature-adaptive, paired native chart simplification, fixed whole role budget.
Selection is based on physical source-sample interpolation error, not target art/held scores.
Propagate genuinely coincident shared edge stations, preserve original UV/material samples."""
import runpy; globals().update(runpy.run_path(str(__import__("pathlib").Path(__file__).parent/"prior-hair-charts.py")))
import itertools,heapq
BUDGET=6200 # motion remainder 53,709T => <=59,909T, before degenerate omission
pairinfo={};byvertex=collections.defaultdict(set);rawN=g.array(at["NORMAL"]);wallKey=lambda v:tuple(local[v])+tuple(rawN[v])
for a,b in pairs:
 A,B=charts[a],charts[b];gr=np.stack([A['grid'],B['grid']]);r,c=gr.shape[1:];p=P[gr]
 # True source distances through each named rail, shared parameter from average adjacent physical segment length.
 d=np.linalg.norm(np.diff(p,axis=1),axis=-1).mean((0,2));t=np.r_[0,np.cumsum(d)];assert np.all(np.diff(t)>0);t=t/t[-1]
 u=A['cross'].astype(float);u=(u-u[0])/(u[-1]-u[0])
 # Mandatory exact root/tip, maximum measured width, wall endpoints and cap cardinal corners.
 ks={0,1,r-2,r-1,int(np.argmax(np.linalg.norm(p[0,:,0]-p[0,:,-1],axis=1)))}
 cs={0,c//2,c-1}
 if a==0:
  # A circumferential support cannot use five meridians regardless of longitudinal density.
  # First source-only selection had >36mm p95 in its native cap; no GLB rendered.
  # Fix 32 actual circumferential segments and eight broad longitudinal source stations.
  ks={0,4,8,12,16,21,27,32};cs=set(range(0,161,5))
 wallmap=[]
 for w in pairWalls[a]:
  k=w['side'];m={wallKey(gr[z,i,k]):(z,i)for z in [0,1]for i in range(r)}
  wi={m[wallKey(v)]:int(v)for v in w['wallIDs']}
  rr=sorted(set(i for z,i in wi));assert all((z,i)in wi for z in [0,1]for i in rr),(a,w["id"],rr,[(z,i)for z in [0,1]for i in rr if (z,i)not in wi])
  ks.update([rr[0],rr[-1]]);assert rr==list(range(rr[0],rr[-1]+1))
  t0=w['F'][0];q=np.array([m[wallKey(v)]for v in t0]);sg=int(np.sign(np.linalg.det(q[1:]-q[0])))
  wallmap.append({'id':w['id'],'k':k,'rows':rr,'by':wi,'sign':sg})
 pairinfo[a]={'b':b,'gr':gr,'P':p,'t':t,'u':u,'R':ks,'C':cs,'walls':wallmap,'r':r,'c':c}
 # Native exact duplicates on source *edge rails*, not arbitrary overlapped surfaces or nearby coordinates.
 for z in [0,1]:
  for j in [0,c-1]:
   for i in range(r):byvertex[tuple(local[gr[z,i,j]])].add((a,i,j))
shared=collections.defaultdict(set);edgeShares=collections.Counter()
for key,coords in byvertex.items():
 if len(set(a for a,i,j in coords))<2:continue
 for (a,i,j),(b,k,l0) in itertools.combinations(coords,2):
  if a!=b:
   edgeShares[tuple(sorted([a,b]))]+=1
   shared[a,i].add((b,k));shared[b,k].add((a,i))
# Exact rows at point/rail equality synchronized, even where intentionally coincident edges are only partial.
def closure(items):
 seen=set(items);todo=list(items)
 while todo:
  x=todo.pop()
  for q in shared[x]-seen:seen.add(q);todo.append(q)
 return seen
mandatory=closure([(a,i)for a,q in pairinfo.items()for i in q['R']])
for a,i in mandatory:pairinfo[a]['R'].add(i)
def tri(q,rr=None,cc=None):
 rr=q['R']if rr is None else rr;cc=q['C']if cc is None else cc
 return 4*(len(rr)-1)*(len(cc)-1)+sum(2*(sum(w['rows'][0]<=i<=w['rows'][-1]for i in rr)-1)for w in q['walls'])
def currentT():return sum(tri(q)for q in pairinfo.values())
# Direct same original chart selected vertices; within a cell use source row arc-length and source across parameter.
# Actual triangles are evaluated piecewise, not bilinear invented thickness.
def dist(q,rr=None,cc=None):
 rr=np.array(sorted(q['R']if rr is None else rr));cc=np.array(sorted(q['C']if cc is None else cc));t,u=q['t'],q['u'];p=q['P']
 r=np.clip(np.searchsorted(rr,np.arange(q['r']),side='right')-1,0,len(rr)-2);c=np.clip(np.searchsorted(cc,np.arange(q['c']),side='right')-1,0,len(cc)-2)
 a,b=rr[r],rr[r+1];d,e=cc[c],cc[c+1];v=((t-t[a])/(t[b]-t[a]))[None,:,None,None];h=((u-u[d])/(u[e]-u[d]))[None,None,:,None]
 A=p[:,a[:,None],d[None,:]];B=p[:,a[:,None],e[None,:]];C=p[:,b[:,None],d[None,:]];D0=p[:,b[:,None],e[None,:]]
 # same fixed diagonal source (a,d); interpolation within actual triangle.
 est=np.where(v<=h,A*(1-h)+B*(h-v)+D0*v,A*(1-v)+C*(v-h)+D0*h)
 return np.linalg.norm(p-est,axis=-1)
assert currentT()<BUDGET,(currentT(),BUDGET)
print('Initial',currentT(),'shared pairs',len(edgeShares),'stations',len(mandatory),flush=True)
# Greedy residual max: per pair propose adding worst omitted source row or column. 
# Evaluate cost benefit; cap support uses lower weight and fixed <=1000 T.
# For count-bound selection use max+P95 physical sample error, equal criteria across actual shapes.
def severity(e):return float(e.max()+np.quantile(e,.95)*.50)
history=[];steps=0
while True:
 options=[]
 for a,q in pairinfo.items():
  if a==0:continue # fixed actual circumferential support above
  E=dist(q);base=severity(E);r0=sorted(q['R']);c0=sorted(q['C']);old=tri(q)
  if base<.00045:continue
  # Worst per-row /col among all unretained, and actual chart curvature contribution.
  for axis,S,kmax in [('row',q['R'],q['r']),('col',q['C'],q['c'])]:
   cand=sorted(set(range(kmax))-S,key=lambda i:-float(E[:,i,:].max() if axis=='row' else E[:,:,i].max()))[:2]
   for i in cand:
    if axis=='row':
     add=closure([(a,i)]);affected=collections.defaultdict(set)
     for k,j in add:
      if j not in pairinfo[k]['R']:affected[k].add(j)
     cost=sum(tri(pairinfo[k],pairinfo[k]['R']|v)-tri(pairinfo[k])for k,v in affected.items())
     nx=dist(q,q['R']|affected[a],q['C'])
     capT=tri(pairinfo[0],pairinfo[0]['R']|affected.get(0,set()))
    else:
     affected={};cost=tri(q,q['R'],q['C']|{i})-old;nx=dist(q,q['R'],q['C']|{i});capT=tri(q,q['R'],q['C']|{i})if a==0 else tri(pairinfo[0])
    if currentT()+cost>BUDGET or capT>1000 or cost<=0:continue
    benefit=max(0,base-severity(nx))
    # Prefer narrow/outer primary source geometry over hidden scalp and underlayers; no hidden truth tuning.
    weight=.40 if a==0 else .70 if 20<=a<=34 else 1.
    value=weight*(benefit+.020*base)/np.sqrt(cost)
    options.append((value,a,axis,i,affected,cost,base,severity(nx)))
 if not options:break
 v,a,axis,i,affected,cost,e0,e1=max(options,key=lambda x:(x[0],-x[1],x[2],-x[3]))
 if axis=='row':
  for k,ii in affected.items():pairinfo[k]['R'].update(ii)
 else:pairinfo[a]['C'].add(i)
 history.append({'piece':a,'axis':axis,'index':i,'costT':cost,'beforeMM':1000*e0,'afterMM':1000*e1});steps+=1
 if currentT()>=BUDGET-4:break
print('final',currentT(),'steps',steps,flush=True)
records=[]
for a,q in pairinfo.items():
 e=dist(q);rec={'outerChart':a,'innerChart':q['b'],'sourceRows':q['r'],'sourceCols':q['c'],'selectedRows':sorted(q['R']),'selectedCols':sorted(q['C']),'selectedTriangleCount':tri(q),'nativeTriangleCount':len(charts[a]['F'])+len(charts[q['b']]['F'])+sum(len(walls[w['id']]['F'])for w in q['walls']),'actualSourceSampleParameterErrorMM':{'p50':float(np.quantile(e,.5)*1000),'p95':float(np.quantile(e,.95)*1000),'max':float(e.max()*1000)}}
 records.append(rec);print(a,len(q['R']),len(q['C']),tri(q),rec['actualSourceSampleParameterErrorMM'],flush=True)
# Validate actual exact coincident edge coordinate selected in all mapped rows, same current rest field later.
for tup in byvertex.values():
 found=[(a,i,j)for a,i,j in tup if i in pairinfo[a]['R']]
 if len(set(a for a,i,j in tup))>1:assert len(found) in (0,len(tup))
rec={'sourceSHA':sha(s),'wholeRoleMotionRemainderT':53709,'hairBudgetT':BUDGET,'predictedHairT':currentT(),'physicalSourceChartPatches':len(pairinfo),'sourceCapT':len(charts[0]['F'])+len(charts[1]['F']),'selectedCapT':tri(pairinfo[0]),'sourceExactSharedRailPairCount':len(edgeShares),'sharedPointPairCounts':{f'{a}/{b}':v for (a,b),v in edgeShares.items()},'pieceRecords':records,'selections':history,'scope':'Exact native outer/inner chart original point samples preserved at selected stations; original atlas indices, same root/tip and side-wall ranges; paired rows and genuine exact shared native rail row synchronization.'}
(D/'stage/prior-hair-selection.json').write_text(json.dumps(rec,indent=2))
