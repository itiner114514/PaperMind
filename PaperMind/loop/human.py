"""Set up the optional human comparison. Emits no duration or omissions without real annotations."""
from loop.connector import *
import statistics,random,numpy as np
from loop.score import truth,match
def prepare():
    # Use two disjoint sets of pages, matched by reference object count.
    p=read(PLAN);ks=[k for k in p['pool'] if k not in p['sets']['F3']+p['sets']['R3'] and int(k)>80]
    r=random.Random(502);ks=r.sample(ks,24);ks.sort(key=lambda k:sum(META[k]['counts'].values()))
    groups=[[],[]]
    for a,b in zip(ks[::2],ks[1::2]):
        if r.random()<.5:a,b=b,a
        groups[0].append(a);groups[1].append(b)
    info={}
    for n,title in enumerate(['纯手工计时','预标注计时']):
        pid=project(title);info[title]=dict(project=pid,pages=groups[n])
        if api('GET',f'projects/{pid}')['task_number']:continue
        payload=[]
        for k in groups[n]:
            check_train(k);w,h,b=raw(k)
            item=dict(data=dict(key=k,image=APP+'/asset/'+k,note='仅校正题目、说明、答题区，完成整页后提交。'))
            if n:item['predictions']=[prelabel(w,h,b,[],'D0')]
            payload.append(item)
        api('POST',f'projects/{pid}/import',payload)
    put(O/'human-protocol.json',info,True);return info
def measure(info, exported=None):
    """Keep old page timers for audit only. One valid first-action trial per page."""
    from loop.timing import clock_record
    result={}
    for key,a in info.items():
        rows=[];legacy=[];conflicts=[]
        tasks=exported[key] if exported is not None else api('GET',f"projects/{a['project']}/export?exportType=JSON&download_all_tasks=true")
        for t in tasks:
            k=t['data']['key'];assert k in a['pages']
            measured=[]
            for ann in t['annotations']:
                if ann.get('was_cancelled'):continue
                rec=clock_record(ann)
                if rec is None:
                    legacy.append(dict(key=k,task=t['id'],annotation=ann['id'],page_seconds=ann.get('lead_time'),
                                       draft_created_at=ann.get('draft_created_at'),submitted_at=ann.get('created_at')))
                else:measured.append((ann,rec))
            if len(measured)!=1:
                if measured:conflicts.append(k)
                continue
            ann,rec=measured[0];boxes=[]
            for r in ann['result']:
                q=r['value']
                if r['type']=='rectanglelabels' and q['rectanglelabels'][0] in CN[:3]:
                    x,y,w,h=[q[i]*10 for i in ('x','y','width','height')]
                    boxes.append([x,y,x+w,y+h,1,CN.index(q['rectanglelabels'][0])])
            gt=truth(k)
            rows.append(dict(key=k,task=t['id'],annotation=ann['id'],repeated=any(r['task']==t['id'] for r in legacy),**rec,miss=len(gt)-len(match(boxes,gt)),total=len(gt)))
        timed=[r['seconds'] for r in rows if r['seconds'] is not None]
        result[key]=dict(finished=len(rows),timed=len(timed),rows=rows,legacy=legacy,conflicts=conflicts)
        if len(rows)==12:
            result[key].update(median_seconds=statistics.median(timed) if timed else None,
                               miss_rate=sum(r['miss'] for r in rows)/sum(r['total'] for r in rows))
    put(O/'human-results.json',result)
    print({k:v['finished'] for k,v in result.items()})
    return result
if __name__=='__main__':measure(prepare())
