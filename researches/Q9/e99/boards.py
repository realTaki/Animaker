"""Presentation from frozen actual native evaluation arrays; no new capture/fit."""
from pathlib import Path
import json,numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from common import normal
r=json.loads(Path('evaluation.json').read_text());s=json.loads(Path('source-qualification.json').read_text())
z=np.load('actual-evaluation-private.npz',allow_pickle=False)
f=z['F'];cams=r['actual_camera_cases'];colors={'source':'#303f4b','A':'#177d8a','B':'#d47b33'}
def axes(y,p):
    a,b=np.deg2rad([y,p]);right=np.array([np.cos(a),0,-np.sin(a)]);back=np.array([np.sin(a)*np.cos(b),np.sin(b),np.cos(a)*np.cos(b)]);up=np.cross(back,right);return np.stack([right,up,back])
def patch(ax,arm,k,wire=True):
    p=z[arm+'_P'];o=z[arm+'_owner_'+str(k)]
    M=axes(*cams[k]); n,_=normal(p[f]);nn=n@M.T;light=np.array([-.35,.55,.75]);light/=np.linalg.norm(light)
    v=np.clip(.3+.65*(nn@light),.16,.95)
    im=np.ones((*o.shape,3))*.965;mask=o>=0
    im[mask]=v[o[mask],None]*np.array([.82,.9,.99])+0.03
    ax.imshow(im,extent=(-40,40,-40,40),origin='upper')
    if wire:
        xy=((p-np.array([0,0,30]))@M.T)[:,:2]
        ax.add_collection(LineCollection(xy[f[:,[0,1,2,0]]],linewidths=.52,colors='#34515c',alpha=.78))
    ax.set_xlim(-22,22);ax.set_ylim(-36,36);ax.set_aspect('equal');ax.axis('off')
fig=plt.figure(figsize=(12.9,9.3),layout='constrained',facecolor='#f6f8fa')
gs=fig.add_gridspec(3,6,height_ratios=[1.15,1.15,1.1])
for i,arm in enumerate(('source','A','B')):
    for row,k in enumerate((0,3)):
        ax=fig.add_subplot(gs[row,2*i:2*i+2]);patch(ax,arm,k)
        lab=('native source' if arm=='source' else 'A axial quartic' if arm=='A' else 'B nonmonotone asymmetry')
        ax.set_title(lab+(' • front' if row==0 else ' • yaw −35°, tilt +15°'),fontsize=10.5,color=colors[arm],fontweight='bold')
        if row==1 and arm!='source':
            x=r['output'][arm]['actual_raster'][k];ax.text(0,-35,f"actual pixel IoU {x['iou']:.4f} | depth MAE {x['depth_mm']['mae']:.3f} mm",ha='center',va='bottom',fontsize=7.5)
ax=fig.add_subplot(gs[2,:3]);y=z['held_xy'].reshape(6,4,2)[:,0,1];target=z['source_gap'].reshape(6,2)
for col,linestyle,lbl in [(0,'-','|x|=12mm'),(1,'--','|x|=7.5mm')]:
    ax.plot(y,target[:,col],linestyle,color=colors['source'],marker='o',linewidth=1.8,label='Native '+lbl)
    for arm in ('A','B'):
        a=z[arm+'_gap'].reshape(6,2)
        ax.plot(y,a[:,col],linestyle,color=colors[arm],marker='.',linewidth=1.45,label=(arm+' '+lbl))
ax.axhline(0,color='#aab0b5',linewidth=.7);ax.set_title('Held actual bilateral depth gap (12 paired native rays)',fontsize=10,fontweight='bold');ax.set_xlabel('Y from knee joint (mm)');ax.set_ylabel('Z left − right (mm)');ax.legend(fontsize=6,ncol=2);ax.grid(alpha=.16)
ax=fig.add_subplot(gs[2,3:]);labels=['Train 21\nRMS','Held 24\nRMS','Held gap\nRMS','Native 36\nvertex RMS'];a=r['output']['A'];b=r['output']['B']
vals=[[x['train']['rms'],x['held_actual_ray']['rms'],x['held_bilateral_gap']['rms'],x['native']['native_vertex_error_mm']['rms']] for x in [a,b]]
k=np.arange(4)
for i,(arm,val) in enumerate(zip(('A','B'),vals)):
    bars=ax.bar(k+(i-.5)*.32,val,.32,label=arm,color=colors[arm])
    for t,h in zip(bars,val):ax.text(t.get_x()+t.get_width()/2,h+.025,f'{h:.3f}',ha='center',fontsize=8)
ax.set_xticks(k,labels,fontsize=8);ax.set_ylim(0,1.2);ax.set_ylabel('Error (mm)');ax.set_title('Better training does not mean better held shape',fontsize=10,fontweight='bold');ax.legend();ax.grid(axis='y',alpha=.16)
fig.suptitle('Q9/e99  |  actual CC0 native anterior knee chart — 49 facets, 36 vertices\nBoth absolute 8/8; B comparative 2/4 rejected  •  same source chart, 9 coefficients, 21 observations',fontweight='bold',fontsize=15)
fig.savefig('actual-knee-comparison.jpg',dpi=145,pil_kwargs={'quality':94});plt.close(fig)

# All 5 actually evaluated CPU raster views, common-depth residual over actual overlap.
fig,axs=plt.subplots(3,5,figsize=(12.4,8.6),layout='constrained',facecolor='#f6f8fa')
for k,cam in enumerate(cams):
    patch(axs[0,k],'source',k,True);axs[0,k].set_title(f'{cam[0]:+}° yaw, {cam[1]:+}° tilt',fontsize=10)
    d0=z['source_depth_'+str(k)];o0=z['source_owner_'+str(k)]
    for row,arm in [(1,'A'),(2,'B')]:
        d=z[arm+'_depth_'+str(k)];o=z[arm+'_owner_'+str(k)];m=(o0>=0)&(o>=0);err=np.full(d.shape,np.nan);err[m]=d[m]-d0[m]
        a=axs[row,k]
        im=a.imshow(err,cmap='coolwarm',vmin=-2,vmax=2,extent=(-40,40,-40,40),origin='upper');a.set_xlim(-22,22);a.set_ylim(-36,36);a.axis('off')
        x=r['output'][arm]['actual_raster'][k];a.set_title(f"{arm}  IoU {x['iou']:.4f}\nMAE {x['depth_mm']['mae']:.3f}mm",fontsize=8)
fig.colorbar(im,ax=axs[1:,:],label='Actual common depth candidate − source (mm)',location='right',shrink=.67)
fig.suptitle('Actual frozen isolated native mesh projections • 5 fixed cameras\nSource true native indexed 49T; A/B signed depth error from full actual saved raster, no full-body model claim',fontsize=14,fontweight='bold')
fig.savefig('actual-knee-all-views.jpg',dpi=135,pil_kwargs={'quality':93});plt.close(fig)
