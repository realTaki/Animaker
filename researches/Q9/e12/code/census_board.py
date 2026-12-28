from pathlib import Path
import json,matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import sys
D=Path(sys.argv[1]).resolve().parent;b=json.loads(Path(sys.argv[1]).read_text())
rows=b['representative_character_records'];order=['CC0 custom','game conversion','VRoid template','AI-generation claim']
rows=sorted(rows,key=lambda r:(order.index(r['source_class']),r['native_triangle_total']))
N=len(rows);y=np.arange(N);names=[r['model'].replace('Miry-','Miry ').replace('-Neural4D',' / Neural4D').replace('_kemomimi',' kemomimi')for r in rows]
c={'head':'#527eaa','hair':'#b75b46','hair_mixed':'#d99c61','body':'#72a09a','clothing':'#d1b565','accessory':'#827ba8','unknown':'#d2d5d5'}
labels=[('head','Known head'),('hair','Pure hair'),('hair_mixed','Hair + beret'),('body','Body skin'),('clothing','Clothes'),('accessory','Accessories / animal parts'),('unknown','Unclassified')]
fig,axs=plt.subplots(1,3,figsize=(19,10.3),gridspec_kw={'width_ratios':[2.35,1.0,1.1],'wspace':.12},sharey=True)
fig.patch.set_facecolor('#f7f6f0')
for a in axs:
 a.set_facecolor('#f7f6f0');a.spines[['top','right','left']].set_visible(False);a.tick_params(axis='y',length=0);a.grid(axis='x',alpha=.14)
head=[];hair=[];hm=[];body=[];cl=[];acc=[];u=[];masses=[];edges=[];raw=[]
for r in rows:
 s=r['semantic_T'];head.append(r['head_known_T']/1000);hair.append(s['hair']/1000);hm.append(s['hair_mixed']/1000);body.append(s['body_skin']/1000);cl.append(s['clothing']/1000);acc.append((s['accessory']+s['animal_ears']+s['tail'])/1000);u.append(s['unclassified']/1000);h=r['hair_connectivity'];masses.append(h['exact_position_weld']['vertex_masses']);edges.append(h['exact_position_weld']['edge_islands']);raw.append(h['raw']['vertex_masses'])
stack=np.zeros(N)
for (k,label),data in zip(labels,[head,hair,hm,body,cl,acc,u]):
 a=axs[0];a.barh(y,data,left=stack,height=.72,color=c[k],label=label,edgecolor='#f7f6f0',linewidth=.6,hatch='//' if k=='hair_mixed' else None);stack+=data
for i,r in enumerate(rows):
 axs[0].text(stack[i]+1,i,f'{r["native_triangle_total"]/1000:.1f}k',va='center',fontsize=10,color='#324455')
axs[0].set_xlim(0,200);axs[0].set_yticks(y,names,fontsize=10);axs[0].invert_yaxis()
axs[0].set_xlabel('Thousands of native triangles (all submitted geometry)',fontsize=10)
axs[0].set_title('A. Whole character allocation',loc='left',fontweight='bold',fontsize=13)
axs[1].barh(y,hair,color=c['hair'],height=.62)
axs[1].barh(y,hm,color=c['hair_mixed'],height=.62,hatch='//')
for i,v in enumerate(np.array(hair)+np.array(hm)):
 axs[1].text(v+.7,i,f'{v:.1f}k',fontsize=9,va='center',color='#324455')
axs[1].set_xlim(0,85);axs[1].set_xlabel('Thousands of triangles',fontsize=10);axs[1].set_title('B. Hair geometry',loc='left',fontweight='bold',fontsize=13)
for i,(a,b0)in enumerate(zip(masses,edges)):
 axs[2].plot([a,b0],[i,i],color='#596c79',lw=2,zorder=1);axs[2].scatter(a,i,c=c['hair'],marker='o',s=55,zorder=2);axs[2].scatter(b0,i,facecolors='none',edgecolors='#25435b',marker='s',s=80,zorder=3)
 axs[2].text(max(a,b0)+6,i,f'{a} / {b0}',va='center',fontsize=9,color='#324455')
axs[2].set_xlim(0,390);axs[2].set_xlabel('Exact-position connectivity counts',fontsize=10);axs[2].set_title('C. Hair connectivity ≠ authored locks',loc='left',fontweight='bold',fontsize=13)
group_colors={'CC0 custom':'#315f58','game conversion':'#355d92','VRoid template':'#8e5149','AI-generation claim':'#8e683b'}
for j in range(N):
 if j and rows[j]['source_class']!=rows[j-1]['source_class']:
  for a in axs:a.axhline(j-.5,color='#8d9b9a',lw=.9)
for l,r in zip(axs[0].get_yticklabels(),rows):l.set_color(group_colors[r['source_class']]);l.set_fontweight('bold')
# descriptive labels only, explicit selection limits.
fig.suptitle('ANIME REFERENCE CENSUS  /  16 distinct character sources',x=.055,y=.973,ha='left',fontsize=22,fontweight='bold',color='#273e52')
fig.text(.055,.925,'Observed median native total: 42.6k T  •  game-converted hair: 4.6–14.8k T / 8–14 vertex masses  •  VRoid-template hair: 8.9–28.7k T / 60–132 masses',fontsize=12,color='#354c60')
fig.legend(*axs[0].get_legend_handles_labels(),ncol=4,loc='lower left',bbox_to_anchor=(.052,.086),frameon=False,fontsize=10)
fig.text(.055,.026,'Hair topology proxies: filled circle = vertex-connected masses, outline square = shared-edge face islands after exact-position weld. Hatched Lily hair includes beret, excluded from pure-hair statistics.\nKaryl head/body material unresolved (gray residual). Variants and headless bodies excluded. All source geometry counts include hidden/overlapping parts. Source classes are not art-quality grades.',fontsize=10,color='#3d5366')
fig.subplots_adjust(left=.166,right=.977,bottom=.175,top=.86)
fig.savefig(Path(sys.argv[2]),dpi=120,facecolor=fig.get_facecolor(),bbox_inches='tight',pad_inches=.13)
print(Path(sys.argv[2]))
