"""Independent evaluation from images, frozen PP-OCRv5 features and per-image AP traces."""
from loop.common import *
import numpy as np,sys,subprocess
from scripts.score_math import plain,norm,line_boxes,intersection,area,ap50,match,CLASSES
def truth(k):
    return np.array([[*e['bbox'],list(CLASSES).index(e['element_type'])] for e in annotations(k)],float)
def page(k,b):
    t=truth(k);m=match(b,t)
    return dict(page=k,n=[int(sum(t[:,4]==c)) for c in range(3)],ap=[[[float(row[4]),int(i in m)] for i,row in enumerate(b) if int(row[5])==c] for c in range(3)])
def summarise(rows):
    ap=[];fn=[];fp=[];n=[]
    for c in range(3):
        total=sum(r['n'][c] for r in rows)
        pairs=[q for r in rows for q in r['ap'][c]]
        ap.append(ap50(pairs,total))
        fixed=[hit for conf,hit in pairs if conf>=.25]
        n.append(total);fn.append(total-sum(fixed));fp.append(len(fixed)-sum(fixed))
    return dict(mAP50=float(np.mean(ap)),ap=ap,miss=fn,false=fp,n=n)
def targets(ids):
    # Select text evaluation units by line geometry only, independently of predictions.
    selected=[]
    for k in ids:
        r=read(SRC/f'{k}.json')
        elems=annotations(k)
        bounds=np.array([e['bbox'] for e in elems])/1000
        boxes=line_boxes(lines(k),r['image_width'],r['image_height'])
        ratio=intersection(boxes,bounds)/area(boxes)[:,None]
        for j,e in enumerate(elems):
            if not plain(e):continue
            q=np.flatnonzero(ratio[:,j]>=.55)
            if len(q)==1:selected.append([k,int(q[0]),norm(e['text'])])
    return selected
def ocr(split,tags):
    target=targets(keys(split));put(O/f'{split}-text.json',target,True)
    subprocess.run([ROOT/'.ocr/bin/python','-m','loop.readscore',split,*tags],check=True)
def detect(split,tags):
    from loop.fit import extract,tensor,DEVICE,YOLO,torch,non_max_suppression
    ids=keys(split);cache=extract(ids)
    with torch.no_grad():
        for tag in tags:
            model=YOLO(paths(tag)[0]).model.float().eval().to(DEVICE)
            base=YOLO(LAYOUT).model.float()
            assert all(torch.equal(x,y.cpu()) for x,y in zip(base.model[:-1].parameters(),model.model[:-1].parameters()))
            rows=[]
            for j in range(0,len(ids),5):
                ks=ids[j:j+5]
                pred=model.model[-1](tensor(cache,ks))[0].cpu()
                det=non_max_suppression(pred,.001,.65,nc=3,max_det=300)
                for k,z in zip(ks,det):
                    w,h,l,t=cache[k][1]
                    b=z.numpy().astype(float)
                    b[:,:4]=((b[:,:4]-[l,t,l,t])/[w,h,w,h]).clip(0,1)*1000
                    rows.append(page(k,b))
            put(O/tag/(split+'-pages.json'),rows)
            s=summarise(rows)
            s.update(read(O/tag/f'{split}-ocr.json'))
            s.update(model=tag,weight_bytes=sum(p.stat().st_size for p in paths(tag)))
            put(O/tag/f'{split}.json',s)
            print(split,tag,s,flush=True)
def seal(tags):
    d={}
    for tag in tags:
        f=O/tag
        det,head=paths(tag)
        files=[det,head,f/'dataset.json']
        if tag!='D0':files+=[f/'fit.json',f/'rec/sealed.json']
        d[tag]={str(x.relative_to(ROOT)):sha(x) for x in files}
    return dict(assets=d,plan=sha(PLAN),split=sha(LOCK),score=sha(Path(__file__)),ocr=sha(Path(__file__).with_name('readscore.py')))
def gate(tags):
    base=read(O/'D0/val.json')
    eligible=['D0']
    for tag in tags[1:]:
        v=read(O/tag/'val.json')
        if v['mAP50']>=base['mAP50']-.005 and v['text']>=base['text']-.01 and max(v['mAP50']-base['mAP50'],v['text']-base['text'])>=.005 and v['weight_bytes']<=base['weight_bytes']*1.1:eligible.append(tag)
    return dict(eligible=eligible,chosen=max(eligible,key=lambda k:read(O/k/'val.json')['mAP50']))
if __name__=='__main__':
    tags=TAGS
    frozen=seal(tags)
    if not (O/'frozen.json').exists():
        ocr('val',tags);detect('val',tags)
        put(O/'frozen.json',dict(frozen,gate=gate(tags)),True)
    assert read(O/'frozen.json')==dict(frozen,gate=gate(tags))
    print(gate(tags))
    ocr('test',tags);detect('test',tags)
