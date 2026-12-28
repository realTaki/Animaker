"""Binding of Pilot's published/rest mesh to its sculpt coordinates, in metres.
Other characters may use ordinary UVs, another transform or material primitives
and different sculpt anchors. These values do not belong to the cage algorithm."""
import numpy as np
from scratch.pilot.adapters.fit.rest_triangles import mesh_triangles
LIFT=.038
def load_head(path):
 return mesh_triangles(path,node='Face',primitive_ids=None,
      keep_face=lambda k,a,tri:np.all(a['TEXCOORD_0'][tri,0]<200,axis=1),
      node_to_fit=np.eye(4))
