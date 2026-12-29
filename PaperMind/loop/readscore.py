"""Score only geometric single-line targets with the exact CTC decoder."""
from loop.common import *
from papermind.ocr import Recognizer
import numpy as np,sys,paddle
from itertools import groupby
import re,unicodedata
def norm(t):
    return re.sub(r'\s+','',unicodedata.normalize('NFKC',re.sub(r'\{[^{}]*区域[^{}]*\}','',t or '')))
def score(split,tags):
    groups=read(O/f'{split}-text.json')
    samples=[]
    for k,g in groupby(groups,key=lambda x:x[0]):
        with np.load(ROOT/f'data/features/{k}.npz') as data:
            for _,idx,ref in g:samples.append((k,idx,ref,data[str(idx)]))
    rec=Recognizer()
    for tag in tags:
        rec.fc.set_state_dict(paddle.load(str(paths(tag)[1])))
        hit=[]
        with paddle.no_grad():
            for start in range(0,len(samples),16):
                batch=samples[start:start+16]
                z=rec.fc(paddle.to_tensor(np.concatenate([row[3] for row in batch])))
                idx=z.argmax(axis=-1).numpy()
                pos=0
                for k,i,ref,x in batch:
                    y=rec.decoder.decode(idx[None,pos:pos+len(x)],is_remove_duplicate=True)[0][0]
                    hit.append(int(norm(y)==ref));pos+=len(x)
        put(O/tag/f'{split}-ocr.json',dict(text=sum(hit)/len(hit),text_total=len(hit),text_correct=sum(hit)))
        print(tag,split,sum(hit),len(hit),flush=True)
if __name__=='__main__':score(sys.argv[1],sys.argv[2:])
