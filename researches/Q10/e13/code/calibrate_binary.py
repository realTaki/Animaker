"""Stronger development-only baseline: binary support with one constant foreground coverage."""
from alpha_model import *
m=Head();base=json.loads((D/'dev-calibration.json').read_text());thresholds=base['actualFixedCandidateThresholdRoster'];opacities=(.025,.05,.075,.10,.15,.20,.30,.50,1.)
table={(t,a):[]for t in thresholds for a in opacities};pan=[];rows=[]
for y in (0,45,-45):
 f0=m.fragments(m.P,y,384);n=composite_ref(f0);f=m.fragments(m.points(DEV,1),y,384);ref=composite_ref(f);assert np.array_equal(ref,composite_fast(f))
 for t,a in table:table[t,a].append(loss(ref,composite_fast(f,t,a),n))
 pan.append((y,ref,n,f))
means={k:float(np.mean(v))for k,v in table.items()};t,a=min(means,key=means.get)
for y,ref,n,f in pan:
 cut=composite_fast(f,t,a);ab=composite_fast(f,.35,1);rows.append((f'{DEV} {y:+d}° | A binary {t} / const. opacity {a}',[n,ref,ab,cut]))
rec={'devSourceSHA':sha(D/'dev-calibration.json'),'developmentOnly':True,'actualThresholdRoster':thresholds,'actualConstantOpacityRoster':opacities,'actualScores':[{'threshold':x,'constantOpacity':b,'viewScores':table[x,b],'meanLoss':means[x,b]}for x,b in table],'selectedThreshold':t,'selectedConstantOpacity':a,'actualMeanDevLoss':means[t,a],'pureBinaryLoss':base['actualMeanScore']['0.35'],'sourceReferenceBExactLoss':0.,'noEvaluationTargetRender':True}
rec['boardSHA']=board(rows,['neutral','true dev alpha blend','best pure binary','stronger A binary+const.'],'Actual author dev-only calibration: competent quantized opacity',D/'actual-stronger-binary-board.jpg')
save_json(D/'binary-calibration.json',rec);print('best',t,a,means[t,a],'pure',rec['pureBinaryLoss'],'hash',sha(D/'binary-calibration.json'),'board',rec['boardSHA'])
