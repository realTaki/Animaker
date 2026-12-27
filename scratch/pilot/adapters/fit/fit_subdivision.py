"""Fit a subdivision *limit approximation* to a fixed reference surface.

The camera, rest transform, topology, stable indices, and named feature rings
do not move. Fit the evaluator, not its control polyhedron; fit inputs are 3D
triangles and controls, not the silhouette of individual validation pictures.
All dimensions in the supplied rest coordinates. VTK used only offline.
"""
from collections import defaultdict
import numpy as np
from scipy import sparse as sp
from scipy.sparse.linalg import lsmr

def subdivision_matrix(n,faces):
    faces=np.asarray(faces,dtype=int)
    if faces.ndim!=2 or faces.shape[1]!=4:raise ValueError('closed quad basis expected')
    F=len(faces);C=sp.coo_matrix((np.full(F*4,.25),(np.repeat(np.arange(F),4),faces.ravel())),shape=(F,n)).tocsr()
    inc=[[] for i in range(n)];edges={};evec=[];adj=[set() for i in range(n)];quad=[]
    for fi,f in enumerate(faces):
        for a,b in zip(f,np.roll(f,-1)):
            inc[a].append(fi);adj[a].add(b);adj[b].add(a);key=tuple(sorted((a,b)))
            if key not in edges:edges[key]=len(evec);evec.append([a,b,[]])
            evec[edges[key]][2].append(fi)
    E=len(evec);rr=[];cc=[];vv=[]
    def add(i,j,x):rr.append(i);cc.append(j);vv.append(x)
    for i,ii in enumerate(inc):
        k=len(ii);add(i,i,(k-2)/k)
        for a in adj[i]:add(i,a,1/k**2)
        for fi in ii:
            for a in faces[fi]:add(i,a,.25/k**2)
    for i,(a,b,ii) in enumerate(evec):
        if len(ii)!=2:raise ValueError('Non-welded control cage')
        row=n+i;add(row,a,.25);add(row,b,.25)
        for f in ii:
            for j in faces[f]:add(row,j,.0625)
    for i,f in enumerate(faces):
        for j,a in enumerate(f):
            add(n+E+i,a,.25);b=f[(j+1)%4];c=f[(j-1)%4];quad.append([a,n+edges[tuple(sorted((a,b)))],n+E+i,n+edges[tuple(sorted((a,c)))]])
    B=sp.coo_matrix((vv,(rr,cc)),shape=(n+E+F,n)).tocsr();assert np.max(abs(np.array(B.sum(1)).ravel()-1))<1e-9
    return B,np.array(quad),adj

def locator(tri):
    import vtk
    from vtk.util.numpy_support import numpy_to_vtk,numpy_to_vtkIdTypeArray
    t=np.asarray(tri,dtype=float);p=vtk.vtkPoints();p.SetData(numpy_to_vtk(t.reshape(-1,3),deep=True));c=vtk.vtkCellArray();c.SetData(numpy_to_vtkIdTypeArray(np.arange(0,t.size//3+1,3,dtype=np.int64),deep=True),numpy_to_vtkIdTypeArray(np.arange(t.size//3,dtype=np.int64),deep=True));m=vtk.vtkPolyData();m.SetPoints(p);m.SetPolys(c);tree=vtk.vtkStaticCellLocator();tree.SetDataSet(m);tree.BuildLocator()
    norms=np.cross(t[:,1]-t[:,0],t[:,2]-t[:,0]);norms/=np.maximum(1e-12,np.linalg.norm(norms,axis=1))[:,None]
    def project(pts):
        q=[];ni=[];ids=[]
        hit=[0.,0.,0.];cell=vtk.reference(0);sub=vtk.reference(0);d=vtk.reference(0.)
        for v in pts:
            tree.FindClosestPoint(v,hit,cell,sub,d);q.append(tuple(hit));ids.append(int(cell));ni.append(norms[int(cell)])
        return np.array(q),np.array(ni),np.array(ids)
    return project

def fit_limit(cage,tri,locked,*,iterations=5,max_step=.0015,ridge=.075,lap=.48):
    V=np.array(cage['vertices'],float);V0=V.copy();faces=np.array(cage['faces']);B,S,adj=subdivision_matrix(len(V),faces);P=locator(tri);n=len(V)
    # Both subdiv vertices and the quad centroids are evaluated so that
    # narrow temple/alar cells do not interpolate across an unobserved ridge.
    basis=sp.vstack([B,(B[S[:,0]]+B[S[:,1]]+B[S[:,2]]+B[S[:,3]])*.25]).tocsr()
    locked=np.unique(np.asarray(list(locked),int));free=np.array(sorted(set(range(n))-set(locked)));mask=np.asarray(basis[:,locked].sum(1)).ravel()<.12
    A=basis[mask];Afree=A[:,free]
    L=sp.lil_matrix((n,n));
    for i,nb in enumerate(adj):
        L[i,i]=1;L[i,list(nb)]=-1/len(nb)
    L=L.tocsr()[:,free];I=sp.eye(len(free));penalty=sp.block_diag([sp.vstack([ridge*I,lap*L])]*3).tocsr()
    metrics=[]
    for it in range(iterations+1):
        rec=A@V;q,N,_=P(rec);s=((q-rec)*N).sum(1);err=np.abs(s)
        metrics.append([float(np.mean(err)),float(np.percentile(err,95)),float(np.percentile(err,99))]);
        if it==iterations:break
        # Reject uncertain almost-tangential nearest matches at large gaps
        # rather than dragging an unrelated part into a new eye/mouth wall.
        robust=np.minimum(1.,max_step*2/np.maximum(abs(s),1e-12))
        F=sp.hstack([Afree.multiply((robust*N[:,k])[:,None]) for k in range(3)]);J=sp.vstack([F,penalty]).tocsr()
        bias=np.concatenate([np.r_[-ridge*(V-V0)[free,k],-lap*(L@(V-V0)[free,k])] for k in range(3)])
        d=lsmr(J,np.r_[s*robust,bias],atol=1e-6,btol=1e-6,maxiter=120)[0].reshape((3,-1)).T
        scale=np.minimum(1.,max_step/np.maximum(1e-12,np.linalg.norm(d,axis=1)));V[free]+=d*scale[:,None]*.88
    return V,metrics
