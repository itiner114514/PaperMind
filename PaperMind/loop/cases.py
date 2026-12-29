"""Compare a feedback snapshot to the same training-side reference used in class.
Keep only the aggregate counts in the exported record. The original never leaves private storage.
"""
from loop.connector import private
from loop.score import truth, match
from loop.common import *
import numpy as np

def describe(page):
    k=page['source']
    check_train(k)
    boxes=np.array(page['boxes'],float).reshape(-1,6)
    boxes[:,:4]*=np.array([1000/page['width'],1000/page['height']]*2)
    gt=truth(k)
    pairs=match(boxes,gt)
    rows={}
    for j,label in enumerate(LABELS):
        n=int((gt[:,4]==j).sum());pred=int((boxes[:,5]==j).sum())
        hit=sum(1 for i in pairs if boxes[i,5]==j)
        rows[label]=dict(reference=n,predicted=pred,matched=hit,miss=n-hit,extra=pred-hit)
    return dict(source=k,model=page['tag'],snapshot=page['snapshot'],lines=len(page['lines']),classes=rows)

if __name__=='__main__':
    rt=private/'runtime'
    audit=[]
    for f in sorted((rt/'events').glob('*.json')):
        e=read(f)
        if not e['task'] or e['source'] not in ['050','046']:continue
        p=rt/e['uid'];s=read(p/'page.json')
        if sha(p/'raw.json')!=s['snapshot']:raise ValueError('Historical prediction changed')
        audit.append(dict(task=e['task'],**describe(s)))
    if audit:
        put(O/'case-audit.json',audit)
        print([(a['task'],a['classes']['question']) for a in audit])
