"""Developer native profiles only. Never opens target assets."""
from native_profiles import *
import argparse,time
p=argparse.ArgumentParser();p.add_argument('root');p.add_argument('out',type=Path);a=p.parse_args();D=a.out;D.mkdir(parents=True,exist_ok=True);st=time.monotonic();profiles={};members=[];sources={}
for src in ('Pee-AvatarSample-A','Bunny-Motherpecker'):
 rows,meta=rings(a.root,src);n=0
 for r in rows:
  w=widths(r,np.arange(r['rings']));mx=w.max()
  if mx<4:continue
  n+=1;label=root_label(w[0]/mx)+'-'+peak_label(r['t'][np.argmax(w)]);q=np.interp(GRID,r['t'],w/mx)
  profiles.setdefault(label,{}).setdefault(src,[]).append(q);members.append({'source':src,**info(r),'family':label})
 meta['profile_count']=n;sources[src]=meta
registry={};meta=[]
for lab in sorted(profiles):
 by=profiles[lab];cnt=sum(len(x)for x in by.values())
 if cnt<3:continue
 q=np.mean([np.median(np.stack(v),axis=0)for v in by.values()],axis=0);q/=q.max();registry[lab]=q-((1-GRID)*q[0]+GRID*q[-1])
 meta.append({'family':lab,'source_counts':{k:len(v)for k,v in by.items()},'shape_development_normalized':q})
sep=[]
for i,a0 in enumerate(meta):
 for b0 in meta[i+1:]:
  sep.append({'a':a0['family'],'b':b0['family'],'normalized_rms_distance':float(np.sqrt(np.mean((a0['shape_development_normalized']-b0['shape_development_normalized'])**2)))})
g={'atleast3_registry_families':len(meta)>=3,'both_point_and_flared':any(x.startswith('point-')for x in registry)and any(x.startswith('flared-')for x in registry),'both_actual_developer_sources':all(x['profile_count']>0 for x in sources.values()),'family_prototypes_separated_ge0015':bool(sep) and all(x['normalized_rms_distance']>=.015 for x in sep)}
np.savez_compressed(D/'private-library.npz',grid=GRID,**registry)
dump(D/'development-receipt.json',{'development_source_sha256':{k:SOURCES[k][1]for k in sources},'sources':sources,'native_profile_count':len(members),'registry':[{'family':x['family'],'source_counts':x['source_counts']}for x in meta],'excluded_small_groups':{k:sum(len(v)for v in b.values())for k,b in profiles.items() if k not in registry},'prototype_separation':sep,'gates':g,'qualified':all(g.values()),'private_library_sha256':sha(D/'private-library.npz'),'elapsed_s':time.monotonic()-st})
dump(D/'private-development-members.json',members)
print(json.loads((D/'development-receipt.json').read_text()),flush=True)
