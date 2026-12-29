"""Sanitize observed-only fit data. All original skirt interior positions and triangle normals excluded."""
import numpy as np,hashlib,json
from pathlib import Path
D=Path(__file__).resolve().parent
a=np.load(D/'private-native-source.npz');b=np.load(D/'private-chart-fit-input.npz')
data={k:a[k]for k in ('bones','bind','parent','Skirt_F','Skirt_J','Skirt_W')}
for n in ('SiroinoSotai_PC','Panties','Socks'):
 for k in ('P','F','J','W'):data[n+'_'+k]=a[n+'_'+k]
data.update({k:b[k]for k in ('chart','marks','mark_pos','topU','topP','topI','hemU','hemP','hemI')})
assert not any(k.startswith('Skirt_')and k not in ('Skirt_F','Skirt_J','Skirt_W')for k in data)
np.savez_compressed(D/'private-fit-context.npz',**data)
receipt={'purpose':'Only fitted garment chart, oracle calibrated visible triangulated marker observations, two exact rim supports, original topology and skin, and independent actual body/underwear/sock known geometry. No actual original skirt interior P/N/UV positions or any held observations.','keys':sorted(data),'fit_input_sha256':hashlib.sha256((D/'private-fit-context.npz').read_bytes()).hexdigest(),'boundary_count':int(len(np.unique(np.r_[b['topI'],b['hemI']]))),'observed_mark_count':len(b['marks'])}
(D/'fit-input-receipt.json').write_text(json.dumps(receipt,indent=2)+'\n')
