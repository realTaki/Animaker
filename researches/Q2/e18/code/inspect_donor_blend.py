"""Read-only Blender 5.2 extended block/SDNA inspection (no Blender execution).
Only mesh/object counts/name/data pointers and original polygon offsets; no textures/scripts.
"""
import zipfile,struct,re,json,hashlib,collections,os
from pathlib import Path
import numpy as np
D=Path(os.environ.get('ANIMAKE_DONOR_WORK', Path(__file__).resolve().parent)).resolve()
z=zipfile.ZipFile(D/'private/akane_ver1.0.zip');r=z.read('akane ver1.0/blend/PC_akane.blend')
assert r[:12]==b'BLENDER-v404'
i=12;blocks=[]
while i+24<=len(r):
 k,ln,p,sdna,nr=struct.unpack_from('<4siQii',r,i);assert i+24+ln<=len(r);blocks.append((k,sdna,p,ln,nr,i+24));i+=24+ln
 if k==b'ENDB':break
assert i==len(r)and blocks[-1][0]==b'ENDB'
_,_,_,ln,_,off=next(q for q in blocks if q[0]==b'DNA1');d=r[off:off+ln];i=0
def magic(m):
 global i
 assert d[i:i+4]==m;i+=4
def num():
 global i
 a=struct.unpack_from('<I',d,i)[0];i+=4;return a
def strings(n):
 global i
 out=[]
 for j in range(n):
  e=d.index(0,i);out.append(d[i:e].decode('utf8','replace'));i=e+1
 i=(i+3)//4*4;return out
magic(b'SDNA');magic(b'NAME');names=strings(num());magic(b'TYPE');types=strings(num());magic(b'TLEN');lens=struct.unpack_from('<'+'H'*len(types),d,i);i+=2*len(types);i=(i+3)//4*4
magic(b'STRC');N=num();sts=[]
for j in range(N):
 ti,nf=struct.unpack_from('<HH',d,i);i+=4;fields=[];offset=0
 for k in range(nf):
  t,n=struct.unpack_from('<HH',d,i);i+=4
  typ,nm,sz=types[t],names[n],lens[t];n0=8 if '*'in nm else sz
  for v in re.findall(r'\[(\d+)\]',nm):n0*=int(v)
  fields.append((typ,nm,offset,n0));offset+=n0
 sts.append({'type':types[ti],'size':lens[ti],'sum_size':offset,'fields':fields})
schema={q['type']:q for q in sts}
def field(s,n):
 v=next(x for x in schema[s]['fields']if x[1]==n);assert schema[s]['size']==schema[s]['sum_size'];return v[2],v[3]
def value(block,typ,n,cat='i'):
 o,s=field(typ,n);assert struct.calcsize('<'+cat)==s;return struct.unpack_from('<'+cat,r,block[-1]+o)[0]
def sname(block):
 # Verified ID struct name member, not a guessed string offset.
 ob=block[-1];io,n=field('ID',next(q[1]for q in schema['ID']['fields']if q[1].startswith('name[')));return r[ob+io:ob+io+n].split(b'\0')[0].decode('utf8','replace')
# Dump exact names and mesh counts. No reliance on guessed Blender object display names.
M=[]
for b in blocks:
 if b[0]!=b'ME\0\0':continue
 assert sts[b[1]]['type']=='Mesh'and b[3]==schema['Mesh']['size']
 v=value(b,'Mesh','totvert');e=value(b,'Mesh','totedge');f=value(b,'Mesh','totpoly');c=value(b,'Mesh','totloop')
 rec={'id_name':sname(b),'vertices':v,'edges':e,'faces':f,'corners':c,'triangulated_face_equivalent':c-2*f}
 # Native face-offset pointer where available, exact authored polygon size histogram.
 opts=[q for q in schema['Mesh']['fields']if 'offset' in q[1].lower()and '*'in q[1]]
 for t,n,o,s in opts:
  ptr=value(b,'Mesh',n,'Q');bb=next((b for b in blocks if b[2]==ptr),None)
  if bb and bb[3]==4*(f+1):
   ar=np.frombuffer(r,dtype='<i4',count=f+1,offset=bb[-1]);sz=np.diff(ar)
   if ar[0]==0 and ar[-1]==c and np.all(sz>=3):rec['authored_face_histogram']=dict((str(int(k)),int(v))for k,v in zip(*np.unique(sz,return_counts=True)));rec['face_offsets_field']=n
 M.append(rec)
O=[]
for b in blocks:
 if b[0]==b'OB\0\0':
  assert sts[b[1]]['type']=='Object';ptr=value(b,'Object','*data','Q');bb=next((b for b in blocks if b[2]==ptr),None)
  rec={'id_name':sname(b),'data_id_name':sname(bb)if bb and bb[0]in(b'AR\0\0',b'ME\0\0')else None}
  mo,_=field('Object','modifiers');q=struct.unpack_from('<Q',r,b[-1]+mo)[0];mods=[];seen=set()
  while q:
   assert q not in seen;seen.add(q);bm=next(x for x in blocks if x[2]==q);st=sts[bm[1]]['type'];baseoff=bm[-1];typ=struct.unpack_from('<i',r,baseoff+field('ModifierData','type')[0])[0];mode=struct.unpack_from('<i',r,baseoff+field('ModifierData','mode')[0])[0];o,s=field('ModifierData','name[64]');name=r[baseoff+o:baseoff+o+s].split(b'\0')[0].decode('utf8','replace');m={'name':name,'sdna_type':st,'type_number':typ,'mode_bits':mode}
   if st=='MirrorModifierData':m.update(axis=value(bm,st,'axis','h'),merge_tolerance=value(bm,st,'tolerance','f'))
   mods.append(m);q=struct.unpack_from('<Q',r,baseoff)[0]
  rec['modifiers']=mods;O.append(rec)
res={'blend_file_SHA256':hashlib.sha256(r).hexdigest(),'bytes':len(r),'header':r[:12].decode(),'validated_bhead_blocks':len(blocks),'mesh_datablocks':M,'object_datablocks':O,'armature_count':sum(b[0]==b'AR\0\0'for b in blocks),'key_datablocks':[{'id_name':sname(b),'totkey_including_basis':value(b,'Key','totkey')}for b in blocks if b[0]==b'KE\0\0'],'scope':'Raw authoring file SDNA structure inspection only; no Blender runtime, modifier stack or pose evaluation.'}
(D/'private'/'donor-akane-blend-receipt.json').write_text(json.dumps(res,indent=2));print(json.dumps(res,indent=2))
