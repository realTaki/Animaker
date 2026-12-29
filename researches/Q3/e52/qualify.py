"""Source known chart and development actual native rig diagnostics only, no candidate."""
from pathlib import Path
import os,json,hashlib,time
import numpy as np
from native_profiles import SOURCES,rings,sha,dump
from skin_ops import raw_map,chart_geometry,selected_weights,hair_set,LBS,pose_world
D=Path(__file__).parent;R=Path(os.environ['ANIMAKE_NATIVE_SOURCE_ROOT'])
DEV=(('Xplus12','x',12),('Zminus12','z',-12))
HELD=(('Yplus12','y',12),('Xminus17','x',-17),('Zplus17','z',17))
def errs(p,a):
    return np.linalg.norm(p[1:-1]-((1-a)*p[:-2]+a*p[2:]),axis=-1)*1000
def main():
    res={}
    for n in SOURCES:
        st=time.process_time(); rows,meta,data=rings(R,n); refs,surf=raw_map(data);m=data['m'];hset=hair_set(m)
        rr=[]; good=[]; N=0
        for r in rows:
            if r['rails']!=4 or r['rings']<24:continue
            N+=1
            try: g=chart_geometry(data,r,refs,surf)
            except AssertionError: continue
            W,werr,raw=selected_weights(data,g,g['physical'],surf)
            P=g['native_local_P'];t=g['t']; a=((t[1:-1]-t[:-2])/(t[2:]-t[:-2]))[:,None,None]
            z=LBS(P,W,g['joints'],g['ibm'],m.world())
            restcheck=float(np.max(np.linalg.norm(z-g['neutral_common_P'],axis=-1))*1000)
            rest=errs(z,a).max(1)
            # Read exact original U,V on each raw alias, reconstruct same rail and U seam index;
            # each original physical rail's own U rank independent of its duplicate seam.
            VUV=[]
            for row in g['physical']:
                qv=[]
                for p in row:
                    uv=[]
                    for _,i,nm,_ in g['lookup'][int(p)]:
                        uv.append(m.array(surf[nm][1]['attributes']['TEXCOORD_0'])[i].astype(float))
                    uv=sorted({tuple(q)for q in uv})
                    qv.append(np.array(uv,float))
                VUV.append(qv)
            # Exact raw U seam duplicates at each physical vertex; no UV identity across changes.
            counts=[len(v) for v in VUV[0]]
            if len(set(tuple(len(x)for x in row)for row in VUV))!=1 or max(counts)>2:continue
            UV=np.stack([np.vstack(row) for row in VUV])
            de=np.abs(UV[1:-1]-((1-a)*UV[:-2]+a*UV[2:]))
            du=de[:,:,0].max(1);dv=de[:,:,1].max(1)
            pool=np.flatnonzero((rest<=.100)&(du<=1e-5)&(dv<=.001))+1
            pool=pool[(pool>=2)&(pool<=len(t)-3)]
            w0=W.reshape(-1,len(g['joints']));mu=w0.mean(0);rg=np.ptp(w0,axis=0)
            js=[i for i,j in enumerate(g['joints']) if int(j)in hset and mu[i]>=.05 and m.nodes[int(j)].get('name') and sum(s.get('name')==m.nodes[int(j)].get('name') for s in m.nodes)==1]
            js.sort(key=lambda i:(-rg[i],-mu[i],int(g['joints'][i])))
            j=int(g['joints'][js[0]]) if js else None
            motion=[]; dev=[]
            if j is not None:
                for tag,ax,deg in DEV:
                    world,_=pose_world(m,j,ax,deg);p=LBS(P,W,g['joints'],g['ibm'],world)
                    move=np.linalg.norm(p-z,axis=-1)*1000
                    motion.append({'tag':tag,'RMS_mm':float(np.sqrt(np.mean(move**2))),'max_mm':float(move.max())})
                    dev.append(errs(p,a).max(1))
            risk=int(np.sum(np.max(dev,axis=0)[pool-1]>=.12)) if len(dev)==2 else 0
            nonadj=bool(len(pool)>=4 and int(pool.max()-pool.min())>=2)
            q=[werr<=1e-6 and restcheck<=.001, bool(len(pool)>=4 and nonadj),j is not None and len(motion)==2,bool(len(motion)==2 and np.sqrt(np.mean([x['RMS_mm']**2 for x in motion]))>=1 and min(x['max_mm'] for x in motion)>=3),risk>=2]
            rec={'owner':r['owner'],'actual_T':r['T'],'actual_rows':len(t),'arc_mm':r['arc_m']*1000,'native_raw_W_rows':raw,'duplicate_W_max_L1':werr,'rest_readback_mm':restcheck,'native_UV_alias_count_per_row':len(UV[0]),'eligible_internal_rows':len(pool),'development_risk_count':risk,'actual_dev_motion':motion,'gates':[bool(v)for v in q],'qualified':bool(all(q))}
            rr.append(rec)
            if all(q):
                good.append((r,g,P,W,z,t,UV,pool,j,rest,du,dv,dev,rec))
        good.sort(key=lambda x:(x[0]['arc_m'],x[0]['owner']))
        selected=[]
        if len(good)>=4:
            ix=np.rint(np.array([.125,.375,.625,.875])*(len(good)-1)).astype(int);assert len(set(ix))==4
            for i in ix:
                r,g,P,W,z,t,UV,pool,j,rest,du,dv,dev,rec=good[i]
                p=D/'private'/f'{n}-{r["owner"]}.npz'
                np.savez_compressed(p,physical=g['physical'],P=P,W=W,Z=z,t=t,UV=UV,pool=pool,joints=g['joints'],ibm=g['ibm'],joint=np.array(j),rest=rest,du=du,dv=dv,dev=np.array(dev),skin_index=np.array(g['skin_index']))
                selected.append({'owner':r['owner'],'private_sha256':sha(p),'eligible_rows':len(pool),'risk_rows_dev':rec['development_risk_count']})
        res[n]={'source_sha256':SOURCES[n][1],'no_authored_clips':not bool(m.doc.get('animations')),'actual_native_hair_joints':len(hset),'all_four_rail_chart_count':N,'actual_chart_scope_count':len(rr),'all_nearstraight_UV_rows':sum(v['eligible_internal_rows']for v in rr),'all_development_risk_rows':sum(v['development_risk_count']for v in rr),'actual_qualifying_charts':len(good),'selected_count':len(selected),'selected':selected,'source_pass':len(selected)==4,'charts':rr,'source_qualification_CPU_seconds':time.process_time()-st}
        print(n,{k:v for k,v in res[n].items()if k!='charts'},flush=True)
    dump(D/'qualification.json',{'scope':'All actual original native P/UV/W known, dev diagnostic source joint qualification only; no A/B or held diagnostic executed. No mesh edit.','sources':res,'all_sources_pass':all(v['source_pass'] for v in res.values()),'actual_held_diagnostic_reads':0,'actual_candidate_ranks':0})
if __name__=='__main__':main()
