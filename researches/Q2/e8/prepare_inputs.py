from pathlib import Path
import urllib.request,hashlib,json,concurrent.futures,subprocess
from PIL import Image,ImageDraw
root=Path(__file__).resolve().parent; d=root/'inputs'; d.mkdir(exist_ok=True)
rev='fe217c372de406426ac25dd5c3dd2dda14643ed4'
gnm='69a73d4e70c0daacdb2af9e71cc8e52260868781'
data={
 'pilot':('turntables/gemini-head-hair-bare-body.mp4','4e2f21f6acc88930aeddd15087c9e84e1d57cdafe811f0010b77eac2f12e9fa6',240,475),
 'manju':('turntables/gemini-bald-bust.mp4','3704afe9090198e4706e040338104d42416a4579e2a8ede9308501d397c630b6',0,239),
 'willow':('turntables/willow-gemini-turntable-silent.mp4','e35a9852a5c5b38eead09fa7ada526218c4e12640d0c537bf45fe7d053aaa66b',0,235)}
def fetch(url,out,expected):
 if not out.exists():
  with urllib.request.urlopen(url,timeout=50) as r:out.write_bytes(r.read())
 sha=hashlib.sha256(out.read_bytes()).hexdigest();assert expected is None or expected==sha
 return {'path':out.name,'sha256':sha,'bytes':out.stat().st_size,'url':url}
def prep(k):
 path,sha,f0,f1=data[k]; src=d/(k+'.mp4'); info=fetch(f'https://raw.githubusercontent.com/realTaki/animake/{rev}/tasks/{k}/inputs/{path}',src,sha)
 # Render an inspection grid of actual frame numbers; selection is before GLR run.
 frames=range(f0,f1+1,20)
 p=d/k;p.mkdir(exist_ok=True)
 expr='+'.join(f'eq(n,{n})' for n in frames)
 subprocess.run(['ffmpeg','-v','error','-threads','1','-i',str(src),'-vf',f"select='{expr}'",'-vsync','0','-threads','1',str(p/'%03d.png')],check=True)
 imgs=sorted(p.glob('*.png'));assert len(imgs)==len(frames)
 board=Image.new('RGB',(6*180,((len(imgs)+5)//6)*340),'white'); draw=ImageDraw.Draw(board)
 for i,(f,img) in enumerate(zip(frames,imgs)):
  im=Image.open(img);im.thumbnail((180,320))
  x=(i%6)*180;y=(i//6)*340;board.paste(im,(x,y+20));draw.text((x+3,y+2),f'f{f}',fill='black')
 board.save(d/(k+'-roster.jpg'),quality=90)
 info['segmentFrameRange']=[f0,f1];info['rosterFrames']=list(frames);return k,info
with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
 jobs=[ex.submit(prep,k) for k in data]
 h=ex.submit(fetch,f'https://raw.githubusercontent.com/google/GNM/{gnm}/gnm/prediction/fitter/sample_data/single_image/image_01.jpg',d/'official-human.jpg',None)
 result=dict(x.result() for x in jobs)
 result['human']=h.result()
(root/'input-acquisition.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps(result,indent=2))
