"""Bulk import predictions and simulated revisions, export by API; only chosen pages."""
from loop.connector import *
from papermind.source import CLASSES
from papermind.geometry import rectify
from collections import defaultdict,Counter
import cv2,numpy as np,sys
lab=defaultdict(list)
for r in read(RUN/'rec/labels.json'):
    if r['split']=='train':lab[r['page']].append(r)
def corrections(k):
    check_train(k)
    w,h,b=raw(k)
    result=[]
    for i,e in enumerate(annotations(k)):
        xy=np.array(e['bbox'])*np.array([w,h,w,h])/1000
        result+=region('g'+str(i),xy,list(CLASSES).index(e['element_type']),w,h)
    ls=lines(k)
    for r in lab[k]:
        i=int(r['id'].split('-')[-1]);x,y=zip(*ls[i]['quad'])
        result+=region('l'+str(i),[min(x),min(y),max(x),max(y)],3,w,h,r['text'])
    return result
def package(k):
    check_train(k)
    w,h,b=raw(k)
    return dict(data=dict(key=k,image=f'{APP}/asset/{k}',note='公开数据离线回放 · 自动对齐修订，非真人标注',origin='public-replay'),predictions=[prelabel(w,h,b,lines(k),'D0')],annotations=[dict(result=corrections(k))])
def snapshot(k,item):
    folder=O/'revisions'/k
    folder.mkdir(exist_ok=True,parents=True)
    correct=next(a for a in item['annotations'] if not a['was_cancelled'])
    assert digest(correct['result'])==digest(corrections(k)),k
    results=correct['result']
    yolo=[];ocr=[];cts=Counter()
    for r in results:
        a=r['value']
        if r['type']=='textarea':
            lid=f"{k}-{r['id'][1:]}"
            src=next(v for v in lab[k] if v['id']==lid)
            ocr.append(dict(src,text=a['text'][0]))
        elif a['rectanglelabels'][0] in CN[:3]:
            i=CN.index(a['rectanglelabels'][0])
            cts[CN[i]]+=1
            x,y,w,h=[a[f]/100 for f in ('x','y','width','height')]
            yolo.append(f'{i} {x+w/2:.8f} {y+h/2:.8f} {w:.8f} {h:.8f}')
    assert len(ocr)==len(lab[k])
    assert yolo==(ROOT/f'data/benchmark/labels/{k}.txt').read_text().splitlines(),k
    (folder/'labels.txt').write_text('\n'.join(yolo)+'\n')
    put(folder/'lines.json',ocr,True)
    im=cv2.imread(str(SRC/f'{k}.jpg'),cv2.IMREAD_COLOR|cv2.IMREAD_IGNORE_ORIENTATION)
    assert sha(SRC/f'{k}.jpg')==META[k]['sha256']
    ls=lines(k)
    rec=[]
    for row in ocr:
        uid=row['id'];i=int(uid.split('-')[1])
        assert cv2.imwrite(str(folder/(uid+'.png')),rectify(im,ls[i]['quad']))
        rec.append(f"{k}/{uid}.png\t{row['text']}\n")
    (folder/'rec.txt').write_text(''.join(rec))
    put(folder/'meta.json',dict(page=k,task=item['id'],annotation=correct['id'],source='ExamOCRBench',image=META[k]['sha256'],group=META[k]['group'],revision=digest(results),boxes=dict(cts),lines=len(ocr),det=sha(folder/'labels.txt'),rec=sha(folder/'lines.json'),status='simulated-reference',privacy='local only; EXIF-stripped derivative for annotation, no claim of full anonymization'),True)
def materialize(tag,ks,pid):
    rows=[read(O/'revisions'/k/'meta.json') for k in ks]
    v=O/tag;v.mkdir(exist_ok=True)
    new=ks if tag=='D0' else ks[-40:]
    plan=read(PLAN)
    stats={'new':len(new),'source':{'self':0,'public':len(ks),'online':0},'newErrorFlags':np.sum([[int(x>0) for x in plan['flags'].get(k,[0]*4)] for k in new],0).tolist(),'boxes':dict(sum((Counter(r['boxes']) for r in rows),Counter())),'ocr':sum(r['lines'] for r in rows),'remaining':336-len(ks)}
    (v/'rec.txt').write_text(''.join((O/'revisions'/k/'rec.txt').read_text() for k in ks))
    (v/'train.txt').write_text(''.join(f'./images/{k}.jpg\n' for k in ks))
    for sub in ['images','labels']:
        (v/sub).mkdir(exist_ok=True)
        for k in ks:
            src=ROOT/f'data/benchmark/images/{k}.jpg' if sub=='images' else O/'revisions'/k/'labels.txt'
            dest=v/sub/(k+src.suffix)
            if not dest.exists():dest.symlink_to(src)
    put(v/'dataset.json',dict(name=tag,parent=None if tag=='D0' else prev(tag),selection=sha(PLAN),project=pid,pages=rows,stats=stats),True)
    print(tag,stats,flush=True)
if __name__=='__main__':
    sets=read(PLAN)['sets'];pid=project('离线回放')
    pages=list(dict.fromkeys(k for tag in TAGS for k in sets[tag]))
    def export():
        return {t['data']['key']:t for t in api('GET',f'projects/{pid}/export?exportType=JSON&download_all_tasks=true')}
    items=export() if api('GET',f'projects/{pid}')['task_number'] else {}
    missing=[k for k in pages if k not in items]
    for i in range(0,len(missing),10):
        payload=[package(k) for k in missing[i:i+10]]
        r=api('POST',f'projects/{pid}/import?return_task_ids=true',payload)
        print(i,r.get('task_count'),r.get('annotation_count'),r.get('prediction_count'),flush=True)
    items=export()
    assert set(items)==set(pages)
    for k in pages:
        if not (O/'revisions'/k/'meta.json').exists(): snapshot(k,items[k])
    for tag in TAGS:materialize(tag,sets[tag],pid)
