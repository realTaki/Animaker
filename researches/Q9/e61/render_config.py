from source import *
from quantize import check_lock
if __name__=='__main__':
    check_lock('candidate-freeze.sha256');c=cfg();assets={}
    for role in c['roleOrder']:
        for arm in c['armOrder']:assets[f'{role}-{arm}']=str(paths(role)['native'] if arm=='F32' else D/'candidates'/f'{role}-{arm}.glb')
    dump(D/'render-config.json',{'assets':assets,'fineResolution':c['res'],'cases':c['cases'],'camera':c['camera']})
