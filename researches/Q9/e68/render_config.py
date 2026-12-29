from source import *
if __name__=='__main__':
 check_lock('candidate-freeze.sha256');c=cfg();c['assets']={role+'-'+arm:str(s['path']if arm=='A'else D/'candidates'/f'{role}.glb')for role,s in SOURCE.items()for arm in ('A','B')}
 dump(D/'render-config.json',c)
