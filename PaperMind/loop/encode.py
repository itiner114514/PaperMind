"""Build PP-OCR training features from reviewer-corrected regions, including newly drawn lines."""
import sys,itertools,numpy as np,cv2
from loop.common import *
from papermind.ocr import Recognizer,resize_line
def encode(k):
    check_train(k)
    v=O/'revisions'/k
    r=Recognizer();out={};labels=[];ignored=[];rec=[]
    for i,a in enumerate(read(v/'crops.json')):
        y=a['text']
        x=r.features([resize_line(cv2.imread(str(v/a['crop'])))]).numpy()[0]
        if not y or '[已遮盖]' in y or any(c not in r.decoder.dict for c in y) or len(y)+sum(c==d for c,d in itertools.pairwise(y))>len(x):
            ignored.append(i);continue
        out[str(i)]=x;labels.append(dict(id=f'{k}-{i}',page=k,text=y,source='api-review',split='train'))
        rec.append(k+'/'+a['crop']+'\t'+y+'\n')
    np.savez(v/'features.npz',**out);put(v/'lines.json',labels,True);put(v/'ignored.json',ignored,True)
    (v/'rec.txt').write_text(''.join(rec))
if __name__=='__main__':encode(sys.argv[1])
