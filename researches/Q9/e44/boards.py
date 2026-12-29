"""Actual frozen dense sampled source contact timeline, equal strict-sample schedules, and exact native contact witness."""
from source import *
import matplotlib;matplotlib.use('Agg')
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
def J(p):return json.load(open(D/p))
def rawset(v):return {tuple(map(int,x))for x in v}
c=cfg();r=J('result.json');g=J('geometry-result.json');sc=J('selected-times.json')
def all_reference(clip):
    z=[];v=g['clips'][clip]
    for row in v['actualReferenceRows']:
      i=row['nativeLatticeIndex'];found=[f for f in (D/'private-strict').glob(f'{clip}-*-{i:02}.npy')if S(f)==row['privateWitnessSHA256']]
      assert found
      x=np.load(found[0]);assert digest(x)==row['actualPairIDsSHA256'];z.append(rawset(x))
    return z
fig,ax=plt.subplots(2,2,figsize=(12,7),layout='constrained');events_by_clip={};refs={}
for j,name in enumerate(c['clips']):
    ref=all_reference(name);refs[name]=ref;base=ref[0];ev=J('private-strict/'+name+'-events.json')
    novel=[len(q-base)for q in ref];allc=[len(q)for q in ref];times=np.arange(65)/32;A=sc['clips'][name]['A'];B=sc['clips'][name]['B'];x=ax[j,0];x.plot(times,allc,'-',color='#5f7282',label='all actual source pairs');x.plot(times,novel,'-',color='#b24739',label='novel vs t0')
    x.scatter(times[A],np.asarray(novel)[A],s=61,facecolors='none',edgecolors='#df942d',linewidth=2,marker='o',label='A 9 strict checks')
    x.scatter(times[B],np.asarray(novel)[B],s=44,color='#218d90',marker='x',label='B 9 strict checks')
    x.set(title=name+' actual dense sampled contacts',xlabel='source clip time (s)',ylabel='strict triangle-pair count');x.legend(fontsize=8);x.grid(alpha=.18)
    q=r['clips'][name]['scores'];labels=['Odd novel pair recall','Odd novel event recall','Short event recall']
    vals={a:[q[a]['actualHiddenNovelUniquePairRecall'],q[a]['actualHiddenNovelEventRecall']['recall'],q[a]['actualHiddenNovelShortEventRecall']['recall']]for a in ['A','B']}
    ax[j,1].bar(np.arange(3)-.18,[x if x is not None else 0 for x in vals['A']],.36,color='#d99537',label='A')
    ax[j,1].bar(np.arange(3)+.18,[x if x is not None else 0 for x in vals['B']],.36,color='#21868d',label='B')
    ax[j,1].set(title=name+' actual hidden-label recall',ylabel='fraction',ylim=(0,1.05),xticks=np.arange(3),xticklabels=labels);ax[j,1].tick_params(axis='x',rotation=15);ax[j,1].legend()
    events_by_clip[name]=[(tuple(x),s,e)for x,s,e in ev if tuple(x)not in base and any(i%2 for i in range(s,e+1))]
fig.suptitle(f'Equal budget native temporal QA — {r["passed"]}/{r["total"]} locked gates; dense sampled truth, not CCD')
fig.savefig(D/'actual-contact-sampling-timeline.png',dpi=170);plt.close(fig)
fig,ax=plt.subplots(2,1,figsize=(11,7),layout='constrained')
for j,name in enumerate(c['clips']):
    ref=refs[name];base=ref[0];pairs=sorted(set().union(*(ref[i]-base for i in range(1,65,2))));a=np.array([[p in x for x in ref]for p in pairs],float)
    xx=ax[j]
    if len(pairs):xx.imshow(a,aspect='auto',cmap='Greys',vmin=0,vmax=1,interpolation='nearest',extent=(-.5,64.5,len(a)-.5,-.5))
    else:xx.text(.5,.5,'No novel hidden pair',ha='center')
    for i in sc['clips'][name]['A']:xx.axvline(i,color='#dc962b',alpha=.65,lw=1.3)
    for i in sc['clips'][name]['B']:xx.axvline(i,color='#218d90',alpha=.65,lw=1.1,ls='--')
    xx.set(title=f'{name}: actual novel original face pairs present (black), A gold / B teal sampling',xlabel='dense native time index (odd indices withheld from proxy)',ylabel='exact novel source face-pair ID ordinal')
fig.savefig(D/'actual-contact-sampling-events.png',dpi=170);plt.close(fig)
# Choose one already-evaluated representative actual hidden event by fixed
# priority, not an invented example: A detects / B misses, jointly missed,
# B detects / A misses, any. Shortest duration/tie clip order and IDs.
cases=[]
for j,(name,ev)in enumerate(events_by_clip.items()):
    a=sc['clips'][name]['A'];b=sc['clips'][name]['B']
    for k,s,e in ev:
       aa=any(i in a for i in range(s,e+1));bb=any(i in b for i in range(s,e+1))
       priority=0 if aa and not bb else 1 if not aa and not bb else 2 if bb and not aa else 3
       cases.append((priority,e-s+1,j,k,s,e,name,aa,bb))
if cases:
    pri,dur,ci,faces,s,e,name,aa,bb=min(cases)
    i=next(j for j in range(s,e+1)if j%2);p,z=read_source();P,dev=state(p,z,name,i/32)
    rr=g['clips'][name]['actualReferenceRows'][i];assert digest(P.astype('<f8'))==rr['sourceGeometrySHA256']and faces in refs[name][i]
    actualF=z['F'];fi=np.asarray(faces,int);vv=P[actualF[fi]]
    localVertices=np.unique(actualF[fi]);near=np.isin(actualF,localVertices).any(1)
    patch=actualF[np.unique(np.r_[np.flatnonzero(near),fi])]
    roi=actualF[z['selected']];ids=np.unique(np.r_[roi.ravel(),actualF[fi].ravel()])
    origin=vv.mean((0,1));x=(P-origin)*1000
    fig=plt.figure(figsize=(10.5,5.2),layout='constrained')
    for j,(F,ids0,ttl)in enumerate([(roi,ids,'Actual native hand/forearm region (x-ray)'),(patch,np.unique(patch),'Actual contacting native one-ring (x-ray)')]):
      ax0=fig.add_subplot(1,2,j+1,projection='3d');ax0.add_collection3d(Poly3DCollection(x[F],facecolor='#94a3b8',edgecolor='#6e7f90',linewidth=.2,alpha=.18))
      for n,col in zip(fi,['#d65341','#258a91']):
         ax0.add_collection3d(Poly3DCollection(x[actualF[[n]]],facecolor=col,edgecolor='black',linewidth=.9,alpha=.95))
      q=x[ids0];lo=q.min(0);hi=q.max(0);md=(lo+hi)/2;span=max((hi-lo).max(),1.)*.58
      ax0.set(xlim=(md[0]-span,md[0]+span),ylim=(md[1]-span,md[1]+span),zlim=(md[2]-span,md[2]+span),xlabel='x mm',ylabel='y mm',zlabel='z mm',title=ttl);ax0.set_box_aspect((1,1,1));ax0.view_init(23,113)
    fig.suptitle(f'Actual {name}, held t={i/32:.5f}s, strict source face IDs {faces[0]} / {faces[1]}\nDense sampled event [{s},{e}]; A detected={aa}, B detected={bb}. Native original geometry, highlighted existing triangles.')
    fig.savefig(D/'actual-contact-sampling-witness.png',dpi=170);plt.close(fig)
    witness={'scope':'Already-evaluated actual hidden source event witness. Deterministic priority A detects/B misses, both miss, B detects/A misses, any; shortest sampled event, fixed clip/pair order. Reconstructed exact original source native pose bytes verified SHA and existing strict original face ID pair. Plotted true original 3D geometry x-ray, not synthetic or ordinary material renderer. No new strict checks or scheduling.','actualOriginalClip':name,'actualDenseSampleIndex':i,'actualTimeSeconds':i/32,'actualExactOriginalFacePairIDs':list(faces),'actualDenseEventStartEndIndices':[s,e],'actualAEventDetected':aa,'actualBEventDetected':bb,'actualOriginalGeometrySHA256':rr['sourceGeometrySHA256'],'actualPrivateReferenceStrictPairSHA256':rr['actualPairIDsSHA256']}
    (D/'witness.json').write_text(json.dumps(witness,indent=2)+'\n');print(witness)
