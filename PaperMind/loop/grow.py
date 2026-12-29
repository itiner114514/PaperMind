"""Operator-selected, reviewed task IDs become a further version. Never trains on predictions alone."""
from loop.connector import *
import argparse,cv2,numpy as np,subprocess,re,collections,shutil
def revision(task,allow_upload=False):
    d=task['data'];uid=d['uid']
    assert re.fullmatch('[0-9a-f]{32}',uid)
    root=private/'runtime'/uid;original=read(root/'page.json')
    event=read(private/'runtime/events'/(d['feedback']+'.json'))
    if event['task']!=task['id'] or event['uid']!=uid:raise ValueError('Wrong feedback')
    if original['split']=='upload':
        if not allow_upload:raise ValueError('External image requires rights, privacy and split approval')
    elif original['split']!='full':raise ValueError('isolated page')
    else:check_train(original['source'])
    assert sha(root/'original')==original['sha'] and sha(root/'raw.json')==original['snapshot']
    ann=[a for a in task['annotations'] if not a.get('was_cancelled') and a['result']]
    if len(ann)!=1:raise ValueError('requires one reviewed annotation')
    a=ann[0];results=a['result'];rev=digest([original['sha'],a['id'],results])
    k='rev'+rev[:16];out=O/'revisions'/k;out.mkdir(exist_ok=True,parents=True)
    if (out/'meta.json').exists():return read(out/'meta.json')
    put(out/'origin.json',dict(source=original['source'],split=original['split'],approved=True,task=task['id'],uid=uid,feedback=d['feedback'],snapshot=original['snapshot']),True)
    shutil.copyfile(root/'masked.jpg',out/'page.jpg')
    im=cv2.imread(str(out/'page.jpg'));h,w=im.shape[:2]
    txt={r['id']:r['value']['text'][0].strip() for r in results if r['type']=='textarea' and r['value'].get('text')}
    labels=[];crops=[];counts=collections.Counter()
    for r in results:
        if r['type']!='rectanglelabels':continue
        q=r['value'];c=CN.index(q['rectanglelabels'][0])
        if q.get('rotation',0) or r.get('image_rotation',0):raise ValueError('rotated region')
        x,y,b,t=[float(q[f])/100 for f in ('x','y','width','height')]
        if not (0<=x<x+b<=1.00001 and 0<=y<y+t<=1.00001):raise ValueError('invalid bounds')
        if c<3:
            labels.append(f'{c} {x+b/2:.8f} {y+t/2:.8f} {b:.8f} {t:.8f}')
            counts[CN[c]]+=1
        elif r['id'] in txt:
            name=str(len(crops))+'.png'
            crop=im[int(h*y):round(h*(y+t)),int(w*x):round(w*(x+b))]
            if crop.size and cv2.imwrite(str(out/name),crop):crops.append(dict(crop=name,text=' '.join(txt[r['id']].split())))
    if not labels:raise ValueError('empty detection labels')
    (out/'labels.txt').write_text('\n'.join(labels)+'\n');put(out/'crops.json',crops,True)
    subprocess.run([ROOT/'.ocr/bin/python','-m','loop.encode',k],check=True)
    row=dict(page=k,task=task['id'],annotation=a['id'],image=original['sha'],source='local-review',group=original['source'] or original['sha'],revision=rev,boxes=dict(counts),lines=len(read(out/'lines.json')),det=sha(out/'labels.txt'),rec=sha(out/'lines.json'),privacy='EXIF removed and sensitive OCR spans masked',training_image=sha(out/'page.jpg'),feature=sha(out/'features.npz'),error=event['kind'])
    put(out/'meta.json',row,True);return row
def advance(tag,parent,ids,allow=False):
    if not re.fullmatch('A[1-9][0-9]*',tag) or tag==parent or not (parent in TAGS+['L1'] or re.fullmatch('A[1-9][0-9]*',parent)):raise ValueError('invalid version')
    folder=O/tag
    if (folder/'release.json').exists():raise FileExistsError(tag)
    data=read(O/parent/'dataset.json');pid=project('课堂复核')
    tasks=api('GET',f'projects/{pid}/export?exportType=JSON&download_all_tasks=true')
    new=[revision(t,allow) for t in tasks if t['id'] in ids]
    assert len(new)==len(ids)>0 and len(set(r['image'] for r in new))==len(ids)
    rows=[x for x in data['pages'] if x['image'] not in {r['image'] for r in new}]+new
    pages=[r['page'] for r in rows];folder.mkdir(exist_ok=True)
    put(folder/'accepted.json',dict(pages=pages,tasks=ids),True)
    stats=dict(pages=len(rows),added=len(rows)-len(data['pages']),reviewed=len(new),by_error=dict(collections.Counter(r['error'] for r in new)),source=dict(collections.Counter(r['source'] for r in rows)),boxes=dict(sum((collections.Counter(x['boxes']) for x in rows),collections.Counter())),ocr=sum(r['lines'] for r in rows))
    put(folder/'dataset.json',dict(name=tag,parent=parent,parent_hash=sha(O/parent/'dataset.json'),pages=rows,stats=stats),True)
    for sub in ['images','labels']:(folder/sub).mkdir(exist_ok=True)
    rec=[]
    for r in rows:
        k=r['page'];check_train(k);v=O/'revisions'/k
        if k.startswith('rev'):
            assert sha(v/'page.jpg')==r['training_image'] and sha(v/'features.npz')==r['feature']
        else:assert sha(SRC/(k+'.jpg'))==r['image']
        for src,dest in [(v/'labels.txt',folder/f'labels/{k}.txt'),(v/'page.jpg' if k.startswith('rev') else SRC/f'{k}.jpg',folder/f'images/{k}.jpg')]:
            if not dest.exists():dest.symlink_to(src)
        rec.append((v/'rec.txt').read_text())
    (folder/'rec.txt').write_text(''.join(rec))
    from loop.fit import fit,extract
    from loop.score import ocr,detect,seal
    from loop.engine import latency
    if not (folder/'fit.json').exists():fit(tag,extract(pages))
    subprocess.run([ROOT/'.ocr/bin/python','-m','loop.ctc',tag],check=True)
    ocr('val',[tag]);detect('val',[tag])
    latency([tag],keys('val')[:6],'latency-'+tag)
    old=read(O/parent/'val.json');new=read(folder/'val.json')
    a=new['mAP50']-old['mAP50'];b=new['text']-old['text']
    ok=a>=-.005 and b>=-.01 and max(a,b)>=.005 and new['weight_bytes']<=old['weight_bytes']*1.1
    gate=dict(eligible=[tag] if ok else [],parent=parent,delta_ap=a,delta_text=b)
    put(folder/'release.json',dict(seal([tag]),gate=gate),True)
    print(tag,stats,gate)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('tag');p.add_argument('parent');p.add_argument('tasks',type=int,nargs='+')
    p.add_argument('--approved-upload',action='store_true',help='Confirm permission, redaction and manual duplicate review for unidentified uploads')
    a=p.parse_args();advance(a.tag,a.parent,a.tasks,a.approved_upload)
