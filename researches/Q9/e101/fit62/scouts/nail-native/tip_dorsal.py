"""Common source-observation-informed dorsal support for both fixed families, frozen before fit."""
from tip_model import *
def dorsal_design(g,roster):
 M=design(g,roster);P=g['P'];L,C,O=domains(g);u=smooth((P[:,1]-1.1169)/(.0012));u[~L]=0.
 assert int((u>0).sum())==37 and int((C&(u>0)).sum())==22 and int((u>0)[g['T']].any(1).sum())==75
 return M*u[:,None,None]
def coef_bounds(g):
 P=g['P'];L,_,_=domains(g);lengthMM=(float(P[L,0].max())-.632)*1000
 return np.array([lengthMM,.5,3.,lengthMM])
def apply(g,M,coef):
 p=g['P']+np.einsum('ncp,p->nc',M[:,:,:len(coef)],coef)
 L,C,O=domains(g);assert np.array_equal(p[~L],g['P'][~L]) and np.array_equal(p[g['P'][:,1]<=1.1169],g['P'][g['P'][:,1]<=1.1169])
 return p
