from source import *
from reorder import lock
if __name__=='__main__':
 lock('candidate-freeze.sha256');c=J(D/'config.json');c['assets']={role+'-'+arm:str(p if arm=='A'else D/'candidates'/f'{role}.glb')for role,(p,*_)in SOURCE.items()for arm in ('A','B')};dump(D/'render-config.json',c)
