from source import *
c=cfg();p,z=source();node=[i for i,x in enumerate(p.nodes)if x.get('name')=='Foot_L'];assert len(node)==1
offset=(np.array(c['raster']['target'])-p.world()[node[0]][:3,3]).tolist()
cases=[{'id':x['id'],'clip':None,'time':0,'yaw':x['yaw'],'pitch':x['pitch'],'offset':offset,'span':c['raster']['spanM']}for x in c['heldCameras']]
cases.append({'id':'combined-native','clip':'Combined_L','time':.81,'yaw':45,'pitch':15,'offset':offset,'span':.29})
asset={'Target':str(PATHS['native']),**{a:str(D/'candidates'/f'{a}.glb')for a in ('A','B')}}
(D/'render-config.json').write_text(json.dumps({'assets':asset,'morphNames':{'Target':'Highheels','A':'Q9e45_ApproxHighheels_A','B':'Q9e45_ApproxHighheels_B'},'cases':cases,'fineResolution':480},indent=2)+'\n')
