"""Ordinary private GLB of four independently reconstructed native closed brush parts; no source geometry."""
from pathlib import Path
import json,hashlib,struct
import numpy as np
D=Path(__file__).resolve().parent;Q=D/'candidate-private';IDs=json.load(open(D/'train/packet.json'))['source_group'];sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest();palette=[[.20,.46,.28,1],[.16,.56,.72,1],[.58,.29,.74,1],[.78,.25,.45,1]]
def export(k):
 a=np.load(Q/f'{k}-geometry.npz');f=a['F'].astype('<u4');assert f.shape==(480,3);buf=bytearray();views=[];acc=[];meshes=[];nodes=[];materials=[]
 def add(x,t,ct,target):
  x=np.ascontiguousarray(x);buf.extend(b'\0'*(-len(buf)%4));i=len(views);views.append({'buffer':0,'byteOffset':len(buf),'byteLength':x.nbytes,'target':target});buf.extend(x.tobytes());j=len(acc);acc.append({'bufferView':i,'componentType':ct,'count':len(x),'type':t});return j
 for i,z in enumerate(IDs):
  P=a[f'P{z}'];assert P.shape==(242,3);p=P.astype('<f4');N=np.zeros_like(P);cr=np.cross(P[f[:,1]]-P[f[:,0]],P[f[:,2]]-P[f[:,0]])
  for j in range(3):np.add.at(N,f[:,j],cr)
  N/=np.linalg.norm(N,axis=1,keepdims=True);assert np.isfinite(N).all();ip=add(p,'VEC3',5126,34962);acc[ip].update({'min':p.min(0).tolist(),'max':p.max(0).tolist()});nn=add(N.astype('<f4'),'VEC3',5126,34962);ix=add(f.ravel(),'SCALAR',5125,34963);meshes.append({'primitives':[{'attributes':{'POSITION':ip,'NORMAL':nn},'indices':ix,'material':i}]});nodes.append({'mesh':i,'name':f'{k} reconstructed lock {z}'});materials.append({'name':f'private identification {z}', 'pbrMetallicRoughness':{'baseColorFactor':palette[i],'roughnessFactor':.8,'metallicFactor':0},'doubleSided':True})
 doc={'asset':{'version':'2.0','generator':'Animake private multi-return experiment'},'buffers':[{'byteLength':len(buf)}],'bufferViews':views,'accessors':acc,'meshes':meshes,'materials':materials,'nodes':nodes,'scenes':[{'nodes':list(range(len(nodes)))}],'scene':0};js=json.dumps(doc,separators=(',',':')).encode();js+=b' '*(-len(js)%4);buf.extend(b'\0'*(-len(buf)%4));p=Q/f'{k}.glb';p.write_bytes(struct.pack('<4sII',b'glTF',2,28+len(js)+len(buf))+struct.pack('<I4s',len(js),b'JSON')+js+struct.pack('<I4s',len(buf),b'BIN\0')+buf);return {'GLB_sha256':sha(p),'T':len(f)*len(IDs),'member_T':len(f),'member_V':242,'mesh_nodes':len(IDs),'source_geometry_not_exported':True}
(D/'export-receipt.json').write_text(json.dumps({k:export(k)for k in 'AB'},indent=2))
