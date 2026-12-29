import pathlib,sys,json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
r=json.loads(pathlib.Path(sys.argv[1]).read_text())
fig,axs=plt.subplots(2,1,figsize=(10.7,7.3),facecolor='#f8fafc',gridspec_kw={'height_ratios':[1,1.08]})
a=axs[0];c=r['observation_status_count'];names=['Strict visible','Hidden exact ray','Pixel owner rejected'];x=[c['strict_visible'],c['hidden_exact'],c['pixel_not_owned']];cc=['#24789d','#aeb7c5','#b97b63'];left=0
for name,v,col in zip(names,x,cc):
 a.barh([0],[v],left=left,color=col,label=name,height=.52)
 a.text(left+v/2,0,str(v)+'\n'+f'{v/1296:.1%}',ha='center',va='center',fontsize=12,color='white'if col!=cc[1]else'#1d3449',weight='bold');left+=v
a.set_xlim(0,1296);a.set_yticks([]);a.set_title('True full-context visibility, 1,296 station × rail × camera queries',loc='left',fontsize=13,weight='bold');a.set_xlabel('Potential observations');a.spines[['right','top','left']].set_visible(False);a.legend(loc='upper center',bbox_to_anchor=(.5,-.25),frameon=False,ncol=3)
a=axs[1];rows=r['station_receipts'];xs=[q['station_row']for q in rows];ys=[q['qualified_rails']for q in rows]
a.bar(xs,ys,color=['#297a97'if q['usable']else'#aeb8c6'for q in rows],width=.7)
for z in [4,8,12,16,20,24,28,32,36]:a.axvspan(z-.4,z+.4,color='#dedfe6',alpha=.6)
a.axhline(3,color='#1f526e',linestyle='--',lw=1.3);a.set_xticks(np.arange(2,38,2));a.set_ylim(0,3.35);a.set_yticks([0,1,2,3]);a.set_ylabel('Qualified distinct rails');a.set_xlabel('Native UV V station, root → tip (light bands held, never observed)');a.set_title('Complete three-rail stations: 8 of 27, all in distal half',loc='left',fontsize=13,weight='bold');a.spines[['right','top']].set_visible(False);a.grid(axis='y',alpha=.2);a.set_axisbelow(True)
for x0 in [10.5,19.5,28.5]:a.axvline(x0,color='#afaeb4',ls=':',lw=1)
fig.suptitle('Actual twisting hair: visible phase support fails',x=.064,y=.98,ha='left',color='#173348',weight='bold',fontsize=21)
fig.text(.064,.928,'Kimi native source • same complete 52,872T context • no reconstruction or held evaluation',color='#44596a',fontsize=11)
fig.tight_layout(rect=[.04,.05,.98,.89],h_pad=4.2);fig.savefig(sys.argv[2],dpi=170,bbox_inches='tight',facecolor=fig.get_facecolor())
