"""Actual saved native raster/mesh data only, no fit/capture."""
import numpy as np,json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from source import normal,emit,sha
r=json.loads(Path('evaluation.json').read_text());s=json.loads(Path('source-qualification.json').read_text())
z=np.load('actual-evaluation-private.npz',allow_pickle=False);f=z['F'];cams=r['actual_camera_cases'];colors={'source':'#303f4b','A':'#177d8a','B':'#d47b33'}
def axes(y,p):
    a,b=np.deg2rad([y,p]);right=np.array([np.cos(a),0,-np.sin(a)]);back=np.array([np.sin(a)*np.cos(b),np.sin(b),np.cos(a)*np.cos(b)]);return np.stack([right,np.cross(back,right),back])
p0=z['source_P'];_,a0=normal(p0[f]);areas={};j0=None
for a in 'AB':
    _,ar=normal(z[a+'_P'][f]);rat=ar/a0;j=int(np.argmin(rat));j0=j if j0 is None else j0;assert j==j0
    areas[a]={'native_face_id':int(z['source_face_ids'][j]),'source_vertex_ids':z['source_vertex_ids'][f[j]].tolist(),'source_area_mm2':float(a0[j]),'actual_candidate_area_mm2':float(ar[j]),'area_ratio':float(rat[j])}
emit('area-witness.json',{'actual_evaluation_arrays_sha':sha('actual-evaluation-private.npz'),'scope':'descriptive min area from existing frozen native arrays only, no new render/eval gate','shared_minimum_face':areas})
def patch(ax,arm,k):
    p=z[arm+'_P'];o=z[arm+'_owner_'+str(k)];M=axes(*cams[k]);n,_=normal(p[f]);nn=n@M.T;light=np.array([-.35,.55,.75]);light/=np.linalg.norm(light)
    v=np.clip(.3+.65*(nn@light),.16,.95);im=np.ones((*o.shape,3))*.965;mask=o>=0
    im[mask]=v[o[mask],None]*np.array([.82,.9,.99])+0.03;im[o==j0]=np.array([.91,.51,.23])
    ax.imshow(im,extent=(-55,55,-55,55),origin='upper')
    xy=((p-np.array([0,20,40]))@M.T)[:,:2]
    ax.add_collection(LineCollection(xy[f[:,[0,1,2,0]]],linewidths=.55,colors='#34515c',alpha=.78))
    ax.add_collection(LineCollection(xy[f[j0][[0,1,2,0]]][None,:,:],linewidths=1.8,colors='#a94b0b'))
    ax.set_xlim(-26,26);ax.set_ylim(-49,49);ax.axis('off')
fig=plt.figure(figsize=(13,9.5),layout='constrained',facecolor='#f6f8fa');gs=fig.add_gridspec(3,6,height_ratios=[1,1,1.07])
for i,arm in enumerate(('source','A','B')):
    for row,k in enumerate((0,3)):
        ax=fig.add_subplot(gs[row,2*i:2*i+2]);patch(ax,arm,k)
        lab={'source':'native source','A':'A uniform rows','B':'B curvature-guided'}[arm]
        ax.set_title(lab+(' | posterior' if row==0 else ' | −35° yaw, +15° tilt'),fontsize=10,fontweight='bold',color=colors[arm])
        val=areas[arm]['actual_candidate_area_mm2'] if arm!='source' else areas['A']['source_area_mm2']
        if row==1:ax.text(0,-48,f'orange native face 3579 | area {val:.2f} mm²',ha='center',va='bottom',fontsize=7.5)
ax=fig.add_subplot(gs[2,:3]);x=np.array(s['side_lattice_y_mm']);d=np.array(s['actual_side_silhouette_posterior_extent_mm'])
ax.plot(x,d,'o-',color=colors['source'],linewidth=1.8,markersize=3,label='Actual shared side outline')
for a,m in [('A','x'),('B','^')]:
    ii=s['arms'][a]['indices'];ax.scatter(x[ii],d[ii],s=58,label=a+' seven rows',marker=m,color=colors[a],zorder=3)
for j in s['feature_indices']:ax.axvline(x[j],linestyle=':',color='#cb7755',alpha=.7)
ax.set_title('Source-visible silhouette and acquisition rows',fontweight='bold',fontsize=10);ax.set_xlabel('Y from ankle bind (mm)');ax.set_ylabel('Posterior extent (mm)');ax.legend(fontsize=7);ax.grid(alpha=.15)
ax=fig.add_subplot(gs[2,3:]);y=z['held_xy'].reshape(12,4,2)[:,0,1];held=z['held_depth'];feat=z['is_feature_held'].reshape(12,4)[:,0]
for yy in y[feat]:ax.axvspan(yy-3.75,yy+3.75,color='#f3ceaa',alpha=.4)
for arm in 'AB':
    e=(z[arm+'_held_pred']-held).reshape(12,4);ax.plot(y,np.sqrt(np.mean(e**2,axis=1)),marker='o',color=colors[arm],label=arm+' held row RMS')
ax.axhline(2,ls='--',color='#999',linewidth=.8);ax.set_title('Actual disjoint held depth error (48 rays)',fontweight='bold',fontsize=10);ax.set_xlabel('True unseen measurement row (mm)');ax.set_ylabel('RMS (mm)');ax.legend(fontsize=7);ax.grid(alpha=.15)
fig.suptitle('Q9/e100 | actual native posterior ankle/Achilles chart, 46 facets\nSame 21 depth measurements, same 9-coeff surface; both 4/8 absolute, B 3/5 comparative: REJECT',fontsize=14,fontweight='bold')
fig.savefig('actual-ankle-comparison.jpg',dpi=145,pil_kwargs={'quality':94});plt.close(fig)
fig,axs=plt.subplots(3,5,figsize=(12.4,8.8),layout='constrained',facecolor='#f6f8fa')
for k,cam in enumerate(cams):
    patch(axs[0,k],'source',k);axs[0,k].set_title(f'{cam[0]:+}° yaw, {cam[1]:+}° tilt',fontsize=10)
    d0=z['source_depth_'+str(k)];o0=z['source_owner_'+str(k)]
    for row,arm in [(1,'A'),(2,'B')]:
        d=z[arm+'_depth_'+str(k)];o=z[arm+'_owner_'+str(k)];m=(o0>=0)&(o>=0);err=np.full(d.shape,np.nan);err[m]=d[m]-d0[m]
        a=axs[row,k];im=a.imshow(err,cmap='coolwarm',vmin=-4,vmax=4,extent=(-55,55,-55,55),origin='upper');a.set_xlim(-26,26);a.set_ylim(-49,49);a.axis('off')
        x=r['output'][arm]['actual_raster'][k];a.set_title(f"{arm} IoU {x['iou']:.4f}\nMAE {x['depth_mm']['mae']:.3f}mm",fontsize=8)
fig.colorbar(im,ax=axs[1:,:],label='Actual common depth candidate − source (mm)',location='right',shrink=.67)
fig.suptitle('Actual frozen native posterior chart projections | five fixed cameras\nTrue source native triangles and saved A/B signed depth, no full-body integration',fontsize=13,fontweight='bold')
fig.savefig('actual-ankle-all-views.jpg',dpi=135,pil_kwargs={'quality':93});plt.close(fig)
