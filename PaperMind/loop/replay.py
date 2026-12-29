"""Offline, standard library only: verify the published weight fingerprints and recompute 7 AP50 results."""
from pathlib import Path
import json,hashlib,bisect
root=Path(__file__).resolve().parents[1]
out=root/'artifacts/loop'
def read(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def ap(rows,c):
    pairs=sorted((pair for r in rows for pair in r['ap'][c]),key=lambda v:-v[0])
    n=sum(r['n'][c] for r in rows);tp=0;pr=[];rec=[]
    for j,(_,y) in enumerate(pairs,1):
        tp+=y;pr.append(tp/j);rec.append(tp/n)
    for i in range(len(pr)-2,-1,-1):pr[i]=max(pr[i],pr[i+1])
    pr.append(0.)
    return sum(pr[bisect.bisect_left(rec,k*.01)] for k in range(101))/101
def replay():
    seal=read(out/'frozen.json')
    assert sha(out/'plan.json')==seal['plan'] and sha(root/'configs/math-v1.json')==seal['split']
    wanted=[r['key'] for r in read(root/'configs/math-v1.json')['pages'] if r['split']=='test']
    for tag,files in seal['assets'].items():
        for k,h in files.items():assert sha(root/k)==h,k
        rows=read(out/tag/'test-pages.json')
        assert [r['page'] for r in rows]==wanted
        scores=[ap(rows,c) for c in range(3)]
        m=sum(scores)/3
        assert abs(m-read(out/tag/'test.json')['mAP50'])<1e-9
        print(tag,len(rows),*(f'{s:.2%}' for s in scores+[m]))
if __name__=='__main__':replay()
