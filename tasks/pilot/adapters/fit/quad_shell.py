"""Design an explicit, editable quad shell. A character supplies rest samples;
the evaluator never consults a camera or a character-specific cylinder.

An O-grid replaces each rectangular region *before* subdivision, so its
outermost ids and surrounding face sides are identical. Walls may run behind
the visible skin; omit the floor to retain literal open boundary loops.
"""
import math
import numpy as np

def shell(rows, sectors, surface, ports, poles):
    if sectors<8 or sectors%4 or any(b<=a for a,b in zip(rows,rows[1:])):raise ValueError('unsupported ring chart')
    pts=[];faces=[];groups={};assigned=set()
    def vertex(p):
        xyz=np.asarray(p,dtype=float)
        if xyz.shape!=(3,) or not np.all(np.isfinite(xyz)):raise ValueError('nonfinite cage point')
        pts.append(xyz.tolist());return len(pts)-1
    ids=[[vertex(surface(2*math.pi*(j/sectors-.5),y)) for j in range(sectors)] for y in rows]
    grid=lambda j,k:ids[k][j%sectors]
    for port in ports:
        name=port['name'];ja,jb,ka,kb=port['cell_rect']
        if not(0<=ja<jb<sectors and 0<ka<kb<len(rows)-1):raise ValueError('port crosses chart boundary')
        cells={(j,k) for j in range(ja,jb) for k in range(ka,kb)}
        if assigned&cells:raise ValueError('overlapping feature ports')
        assigned|=cells
        # Viewed from positive frontal normal: bottom→right→top→left.
        od=[(j,ka) for j in range(ja,jb)]+[(jb,k) for k in range(ka,kb)]+[(j,kb) for j in range(jb,ja,-1)]+[(ja,k) for k in range(kb,ka,-1)]
        outer=[grid(j,k) for j,k in od];rings=[outer]
        uv=[(2*(j-ja)/(jb-ja)-1,2*(k-ka)/(kb-ka)-1) for j,k in od]
        for step in port['layers']:
            new=[]
            for n,(u,v) in enumerate(uv):
                phase=math.atan2(v,u);new.append(vertex(port['point'](phase,step,np.array(pts[outer[n]]))))
            old=rings[-1]
            for n in range(len(old)):
                t=(n+1)%len(old);faces.append([old[n],old[t],new[t],new[n]])
            rings.append(new)
        groups[name]=rings
        if 'floor' in port:
            r=rings[-1];c=vertex(port['floor'](np.array([pts[i] for i in r])))
            # Resolves even N without triangles. These interior valence poles are
            # inside the cavity, outside the deforming rim.
            for n in range(0,len(r),2):faces.append([r[n],r[(n+1)%len(r)],r[(n+2)%len(r)],c])
    for k in range(len(rows)-1):
        for j in range(sectors):
            if (j,k) not in assigned:faces.append([grid(j,k),grid(j+1,k),grid(j+1,k+1),grid(j,k+1)])
    for row,p,reverse in [(ids[0],poles[0],True),(ids[-1],poles[-1],False)]:
        c=vertex(p);r=row if reverse else row[::-1]; # need reverse of neighboring outward face
        for k in range(0,len(r),2): faces.append([r[(k+2)%len(r)],r[(k+1)%len(r)],r[k],c])
    # Remove unused centers of rectangular regions. Landmarks address the
    # compact, deterministic output and never the data-dependent triangle soup.
    keep=sorted(set(i for f in faces for i in f));ix={v:k for k,v in enumerate(keep)}
    return {'vertices':[[round(v,8) for v in pts[i]] for i in keep],
      'faces':[[ix[i] for i in f] for f in faces],
      'loops':{k:[[ix[i] for i in row] for row in rr] for k,rr in groups.items()}}

def validate(cage):
    from collections import Counter
    edges=Counter();directions=Counter();p=np.array(cage['vertices'])
    for f in cage['faces']:
        if len(f)!=4 or len(set(f))!=4:raise ValueError('not a valid quad')
        for a,b in zip(f,f[1:]+f[:1]):
            e=tuple(sorted([a,b]));edges[e]+=1;directions[e]+=1 if b>a else -1
    return {'vertices':len(p),'controlQuads':len(cage['faces']),'weldedEdges':len(edges),'boundaryEdges':sum(n==1 for n in edges.values()),'nonmanifoldEdges':sum(n>2 for n in edges.values()),'misorientedSharedEdges':sum(abs(directions[k])>0 for k,n in edges.items() if n==2),'euler':len(p)-len(edges)+len(cage['faces'])}
