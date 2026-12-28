"""Fallback after the frozen ordinary GLTFLoader run failed before capture:
actual original bind-space head and optional lip overlay triangles only.
Morph POSITION interpolated exactly as in evaluate.py; no skeleton, head-only
shader, UV texture or eye/hair material context. Geometric clay mode is an
independent physical visualization, not a standard-loader appearance test.
"""
from pathlib import Path
import argparse,hashlib,json
import numpy as np
from PIL import Image
import vtk
from vtk.util.numpy_support import numpy_to_vtk,numpy_to_vtkIdTypeArray,vtk_to_numpy
from evaluate import EXPECTED,read_glb,arrhash
from capture import CAMERAS,WEIGHTS

def image_bytes(window):
 r=vtk.vtkWindowToImageFilter();r.SetInput(window);r.ReadFrontBufferOff();r.SetInputBufferTypeToRGB();r.Update()
 p=r.GetOutput();a=vtk_to_numpy(p.GetPointData().GetScalars()).reshape(400,400,3)[::-1].copy()
 return Image.fromarray(a)
def actor(mesh,w,pigment):
 P=mesh['P'].astype(float)+w*mesh['D'].astype(float);F=mesh['I'].astype(np.int64)
 obj=vtk.vtkPolyData();pts=vtk.vtkPoints();pts.SetData(numpy_to_vtk(P,deep=True));obj.SetPoints(pts)
 cells=vtk.vtkCellArray();cells.SetData(numpy_to_vtkIdTypeArray(np.arange(0,3*len(F)+1,3,dtype=np.int64),deep=True),numpy_to_vtkIdTypeArray(F.ravel(),deep=True));obj.SetPolys(cells)
 normals=vtk.vtkPolyDataNormals();normals.SetInputData(obj);normals.ComputePointNormalsOn();normals.ComputeCellNormalsOff();normals.SplittingOff();normals.ConsistencyOff();normals.AutoOrientNormalsOff()
 if pigment:
  c=mesh['attrs'].get('COLOR_0')
  if c is None:color=np.tile([225,191,172],(len(P),1)).astype('uint8')
  else:
   rgb=c[:,:3].astype(float)
   if np.issubdtype(c.dtype,np.integer):rgb/=np.iinfo(c.dtype).max
   rgb=np.clip(rgb,0,1);rgb=np.where(rgb<=.0031308,12.92*rgb,1.055*rgb**(1/2.4)-.055)
   color=np.rint(rgb*255).astype('uint8')
  rgbarr=numpy_to_vtk(color,deep=True,array_type=vtk.VTK_UNSIGNED_CHAR);rgbarr.SetName('Actual GLB vertex tint, linear to sRGB');obj.GetPointData().SetScalars(rgbarr)
 map=vtk.vtkPolyDataMapper();map.SetInputConnection(normals.GetOutputPort());map.ScalarVisibilityOn() if pigment else map.ScalarVisibilityOff()
 if pigment:map.SetColorModeToDirectScalars()
 a=vtk.vtkActor();a.SetMapper(map);a.GetProperty().SetColor(.78,.76,.73);a.GetProperty().SetAmbient(.35);a.GetProperty().SetDiffuse(.65);a.GetProperty().SetSpecular(.06);a.GetProperty().SetSpecularPower(20);a.GetProperty().SetInterpolationToPhong()
 return a
def main():
 ap=argparse.ArgumentParser()
 for k in ('r192','r193','r194','out'):ap.add_argument('--'+k,required=True,type=Path)
 a=ap.parse_args();a.out.mkdir(exist_ok=False,parents=True)
 data={arm:read_glb(getattr(a,arm.lower()),arm) for arm in EXPECTED}
 m=data['R194'][0];data['R194_oldD']=({**m,'D':data['R193'][0]['D']},None)
 window=vtk.vtkRenderWindow();window.SetOffScreenRendering(1);window.SetSize(400,400);window.SetMultiSamples(4)
 r=vtk.vtkRenderer();r.SetBackground(.929,.941,.957);r.AutomaticLightCreationOff();window.AddRenderer(r)
 cam=r.GetActiveCamera();cam.ParallelProjectionOn();cam.SetParallelScale(.085);cam.SetViewUp(0,1,0);cam.SetClippingRange(.01,3)
 target=np.array([0,1.480,.071]);cam.SetFocalPoint(*target)
 receipt={'method':'vtk actual indexed triangle morph diagnostic, geometric smooth normals, separate actual vertex tint only (texture omitted), bind-space head-only; not stock GLTFLoader, rig, full scene or animation material evaluation','vtk':vtk.vtkVersion.GetVTKVersion(),'shapeSources':EXPECTED,'views':[]}
 for arm,(mesh,pen) in data.items():
  for vi,(yaw,pitch,L) in enumerate(CAMERAS):
   ya,pi=np.deg2rad([yaw,pitch]);v=np.array([np.sin(ya)*np.cos(pi),np.sin(pi),np.cos(ya)*np.cos(pi)])
   cam.SetPosition(*(target+.7*v))
   r.RemoveAllLights();main=vtk.vtkLight();main.SetLightTypeToSceneLight();main.SetPosition(*(target+np.array(L)));main.SetFocalPoint(*target);main.SetIntensity(.85);r.AddLight(main)
   for wi,w in enumerate(WEIGHTS):
    for style in ('clay','tint'):
     r.RemoveAllViewProps();r.AddActor(actor(mesh,w,style=='tint'))
     if pen:r.AddActor(actor(pen,w,style=='tint'))
     window.Render();out=a.out/f'{arm}-v{vi}-w{wi}-{style}.png';image_bytes(window).save(out)
     receipt['views'].append({'arm':arm,'w':w,'view':vi,'yaw':yaw,'pitch':pitch,'light':L,'style':style,'target':target.tolist(),'scale':.085,
                              'P_sha':arrhash(mesh['P']),'I_sha':arrhash(mesh['I']),'D_sha':arrhash(mesh['D']),'png':out.name,'sha':hashlib.sha256(out.read_bytes()).hexdigest()})
  print(arm,flush=True)
 (a.out/'receipt.json').write_text(json.dumps(receipt,indent=2));window.Finalize()
if __name__=='__main__':main()
