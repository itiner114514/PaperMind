"""One CPU detector and one resident Paddle worker. Serialized to pin request versions."""
from loop.common import *
import torch,cv2,subprocess,threading,numpy as np
from ultralytics import YOLO
from ultralytics.utils.nms import non_max_suppression
torch.set_num_threads(4)
cv2.setNumThreads(2)
def prepare(im,side=960):
    h,w=im.shape[:2];s=side/max(h,w);W,H=round(s*w),round(s*h)
    l,t=(side-W)//2,(side-H)//2
    a=np.full((side,side,3),114,np.uint8)
    a[t:t+H,l:l+W]=cv2.resize(im,(W,H))[:,:,::-1]
    return np.ascontiguousarray(a.transpose(2,0,1)[None],np.float32)/255,(w,h,W,H,l,t)
def post(y,m,cut=.25):
    w,h,W,H,l,t=m
    a=non_max_suppression(y,.001,.65,nc=3,max_det=300)[0].cpu().numpy().astype(float)
    a[:,:4]=((a[:,:4]-[l,t,l,t])/[W,H,W,H]).clip(0,1)*[w,h,w,h]
    return a[a[:,4]>=cut]
class Engine:
    def __init__(self):
        self.lock=threading.Lock();self.models={};self.worker=None
    def close(self):
        if self.worker:self.worker.stdin.close();self.worker.wait(timeout=15);self.worker=None
    def ocr(self,tag,path):
        if self.worker is None or self.worker.poll()!=None:
            self.worker=subprocess.Popen([ROOT/'.ocr/bin/python','-u','-m','loop.worker'],stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True)
        self.worker.stdin.write(json.dumps([tag,str(path)])+'\n');self.worker.stdin.flush()
        for s in self.worker.stdout:
            if s.startswith('PM>'):
                o=json.loads(s[3:])
                if o is not None:return o
                break
        raise RuntimeError('OCR worker failed')
    @torch.inference_mode()
    def parse(self,tag,path):
        with self.lock:
            if tag not in self.models:
                self.models[tag]=YOLO(paths(tag)[0]).model.float().eval().fuse(verbose=False)
            start=time.perf_counter()
            im=cv2.imread(str(path),cv2.IMREAD_COLOR|cv2.IMREAD_IGNORE_ORIENTATION)
            x,meta=prepare(im)
            b=post(self.models[tag](torch.from_numpy(x))[0],meta)
            mid=time.perf_counter()
            ocr=self.ocr(tag,path)
            end=time.perf_counter()
            return dict(tag=tag,width=meta[0],height=meta[1],boxes=b.tolist(),lines=ocr,det_ms=(mid-start)*1000,total_ms=(end-start)*1000)
def latency(tags,ids,name):
    e=Engine();stats={t:[] for t in tags}
    for t in tags:e.parse(t,SRC/(keys('val')[-1]+'.jpg'))
    for i,k in enumerate(ids):
        for t in tags[i%len(tags):]+tags[:i%len(tags)]:
            p=e.parse(t,SRC/f'{k}.jpg')
            stats[t].append([k,p['det_ms'],p['total_ms']])
        print(name,k,flush=True)
    e.close()
    put(O/(name+'.json'),{t:dict(rows=a,median=np.median([r[2] for r in a]),p95=np.percentile([r[2] for r in a],95)) for t,a in stats.items()})
if __name__=='__main__':
    assert (O/'frozen.json').exists()
    latency(TAGS,keys('val')[:6],'latency-val')
    latency(TAGS,keys('test')[:12],'latency-test')
