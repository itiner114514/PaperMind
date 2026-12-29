"""Audit model increments, repeat paired page bootstrap and recompute AP from the match logs."""
from loop.common import *
from loop.score import summarise
import csv,numpy as np
def interval(rows,counts):
    # Frequency weights implement resampling whole pages while keeping class rankings.
    out=np.zeros(len(counts))
    for c in range(3):
        pairs=np.array([(conf,hit,i) for i,r in enumerate(rows) for conf,hit in r['ap'][c]])
        order=np.argsort(-pairs[:,0],kind='stable')
        hit=pairs[order,1].astype(int);ids=pairs[order,2].astype(int)
        totals=counts@np.array([r['n'][c] for r in rows])
        for t,(n,cs) in enumerate(zip(totals,counts)):
            w=cs[ids];tp=(w*hit).cumsum();pred=w.cumsum()
            pr=np.maximum.accumulate((tp/np.maximum(pred,1))[::-1])[::-1]
            out[t]+=np.r_[pr,0][np.searchsorted(tp/n,np.linspace(0,1,101))].mean()/3
    return out
def main():
    plan=read(PLAN);data={};traces={};table=[]
    rng=np.random.default_rng(421);counts=rng.multinomial(120,[1/120]*120,2000)
    for tag in TAGS:
        p=O/tag;ds=read(p/'dataset.json');v=read(p/'val.json');t=read(p/'test.json')
        rows=read(p/'test-pages.json')
        assert [r['page'] for r in rows]==keys('test')
        for k,val in summarise(rows).items():assert val==t[k]
        if tag!='D0':traces[tag]=interval(rows,counts)
        new=plan['sets'][tag][-40:] if tag!='D0' else []
        errors=np.zeros(4,int)
        for k in new:errors+=np.array(plan['flags'][k])==2
        stats=ds['stats'];base=read(O/prev(tag)/'test.json') if tag!='D0' else t
        row=dict(tag=tag,pages=len(ds['pages']),new=stats['new'],pool_left=stats['remaining'],public=stats['source']['public'],self=0,live=0,regions=sum(stats['boxes'].values()),text_lines=stats['ocr'] if tag!='D0' else 131,validation=v['mAP50'],test=t['mAP50'],gain_pp=100*(t['mAP50']-base['mAP50']),OCR=t['text'],correct=t['text_correct'],n=t['text_total'],bytes=t['weight_bytes'])
        for i,c in enumerate(LABELS):
            for f in ('ap','miss','false'):row[c+'_'+f]=t[f][i]
        for c,x in zip(list(LABELS)+['fp'],errors):row[c+'_severe']=int(x)
        row['dataset']=sha(p/'dataset.json')
        row['weights']=sha(paths(tag)[0]);row['recognizer']=sha(paths(tag)[1])
        for split in ['val','test']:
            if (O/f'latency-{split}.json').exists():
                lat=read(O/f'latency-{split}.json')[tag]
                row[split+'_p50']=lat['median'];row[split+'_p95']=lat['p95']
        table.append(row);data[tag]=row
    intervals={}
    for j in '123':
        diff=(traces['F'+j]-traces['R'+j])*100
        intervals[j]=dict(delta=(data['F'+j]['test']-data['R'+j]['test'])*100,ci=np.percentile(diff,[2.5,97.5]).tolist())
    put(O/'ledger.json',dict(rows=data,bootstrap=intervals))
    with (O/'ledger.csv').open('w',encoding='utf-8-sig') as f:
        wr=csv.DictWriter(f,fieldnames=list(table[0]));wr.writeheader();wr.writerows(table)
    print(intervals)
if __name__=='__main__':main()
