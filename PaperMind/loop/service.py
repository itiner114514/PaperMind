"""Local inference, version promotion, durable feedback, and Label Studio prediction backend."""
import re,io,shutil,threading,functools
from fastapi import FastAPI,Request,HTTPException,UploadFile,File,Form
from fastapi.responses import HTMLResponse,Response
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image,ImageOps,ImageDraw
from loop.connector import *
from loop.engine import Engine,cv2,np
from pydantic import BaseModel,Field
from contextlib import asynccontextmanager
from starlette.middleware.trustedhost import TrustedHostMiddleware
runtime=private/'runtime';runtime.mkdir(exist_ok=True)
state=runtime/'route.json';events=runtime/'events';events.mkdir(exist_ok=True)
if not state.exists():put(state,dict(active=read(O/'frozen.json')['gate']['chosen'],previous=None,deployment=0,canary=None,percent=0))
from loop.restore import SAMPLES
examples=[k for k in SAMPLES if (SRC/f'{k}.jpg').is_file()]
engine=Engine();lock=threading.RLock()
@asynccontextmanager
async def lifespan(app):
    yield
    engine.close()
app=FastAPI(title='PaperMind',lifespan=lifespan)
app.add_middleware(TrustedHostMiddleware,allowed_hosts=['127.0.0.1','localhost'])
app.add_middleware(CORSMiddleware,allow_origins=[LS],allow_methods=['GET'])
@app.middleware('http')
async def local(request:Request,call_next):
    origin=request.headers.get('origin')
    if request.method=='POST' and origin and origin not in (APP,APP.replace('127.0.0.1','localhost')):
        return Response(status_code=403)
    return await call_next(request)
def log(action,data):
    with lock:
        with (runtime/'audit.jsonl').open('a') as f:
            f.write(json.dumps(dict(ts=time.time(),action=action,**data),ensure_ascii=False)+'\n')
def known(s):
    if not re.fullmatch('[0-9a-f]{32}',s):raise HTTPException(404)
    p=runtime/s
    if not (p/'page.json').exists():raise HTTPException(404)
    return p
@app.get('/api/metrics')
def metrics():
    return dict(trials={t:dict(metrics=read(O/t/'test.json'),stats=read(O/t/'dataset.json')['stats']) for t in TAGS},live=read(O/'L1/val.json') if (O/'L1/val.json').exists() else None)
def eligible():
    candidates=read(O/'frozen.json')['gate']['eligible']
    if (O/'latency-L1.json').exists() and 'L1' in read(O/'L1/release.json')['gate']['eligible']: candidates.append('L1')
    for file in sorted(O.glob('A*/release.json')):
        name=file.parent.name
        if re.fullmatch('A[1-9][0-9]*',name) and name in read(file)['gate']['eligible'] and (O/f'latency-{name}.json').exists():
            candidates.append(name)
    if (O/'latency-val.json').exists():
        lat=read(O/'latency-val.json')
        for t in candidates:
            if t.startswith(('A','L')):lat.update(read(O/f'latency-{t}.json'))
        candidates=[t for t in candidates if lat[t]['p95']<=lat['D0']['p95']*1.20]
    return candidates
def verify(tag):
    if tag not in eligible():raise HTTPException(409,'未通过验证集准入')
    frozen=read(O/tag/'release.json' if tag.startswith(('L','A')) else O/'frozen.json')
    if tag not in eligible() or tag not in frozen['gate']['eligible']:raise HTTPException(409,'未通过验证集准入')
    for path,h in frozen['assets'][tag].items():
        if sha(ROOT/path)!=h:raise HTTPException(409,'版本校验失败')
    if not (O/'latency-val.json').exists():raise HTTPException(409,'缺少发布时延记录')
    if tag in eligible():
        scores=read(O/'latency-val.json')
        if tag.startswith(('L','A')):scores.update(read(O/f'latency-{tag}.json'))
        if tag!='D0' and scores[tag]['p95']>scores['D0']['p95']*1.20:raise HTTPException(409,'时延超限')
def sync():
    tasks=[read(p) for p in events.glob('*.json')]
    for t in tasks:
        if t['status']=='pending':
            try:
                obj=api('GET','tasks/'+str(t['task']))
                if any(not a.get('was_cancelled') for a in obj.get('annotations',[])):
                    t['status']='reviewed';put(events/(t['key']+'.json'),t)
            except Exception:t['stale']=True
    return sorted(tasks,key=lambda r:(r['status']!='pending',-r['priority'],r['time']))
@app.get('/',response_class=HTMLResponse)
def home():return Path(__file__).with_name('web.html').read_text()
@app.get('/api/status')
def status():
    with lock:
        t=sync();route=read(state)
        return dict(route=route,tasks=t,pending=sum(x['status']=='pending' for x in t),examples=examples,splits={k:META[k]['split'] for k in examples},eligible=eligible(),gate=read(O/'frozen.json')['gate'],project=project('课堂复核'))
@app.get('/asset/{key}')
def asset(key:str):
    if key in META and (key in examples or (O/f'revisions/{key}/meta.json').exists() or ((O/'human-protocol.json').exists() and any(key in a['pages'] for a in read(O/'human-protocol.json').values()))):
        img=Image.open(SRC/(key+'.jpg')).convert('RGB')
        buf=io.BytesIO();img.save(buf,'JPEG',quality=93)
        return Response(buf.getvalue(),media_type='image/jpeg')
    return Response((known(key)/'masked.jpg').read_bytes(),media_type='image/jpeg')
class Release(BaseModel):
    model:str=''
    percent:int=Field(100,ge=1,le=100)
    rollback:bool=False
@app.post('/api/deploy')
def deploy(v:Release):
    with lock:
        old=read(state)
        tag=(old['active'] if old['canary'] else old['previous']) if v.rollback else v.model
        if not tag:raise HTTPException(409,'没有旧版本')
        verify(tag)
        # A locally uploaded image can also warm up a new installation without sample pages.
        warm=SRC/'031.jpg'
        if not warm.is_file():warm=next(runtime.glob('*/page.png'),None)
        if not warm:raise HTTPException(409,'请先上传一页试卷用于预热')
        p=engine.parse(tag,warm)
        if not p['boxes'] or not p['lines']:raise HTTPException(409,'预热失败')
        pct=100 if v.rollback else v.percent
        new=dict(active=tag if pct==100 else old['active'],previous=old['active'] if pct==100 else old['previous'],canary=tag if pct<100 else None,percent=pct if pct<100 else 0,deployment=old['deployment']+1)
        put(state,new);log('rollback' if v.rollback else 'deploy',new)
        return new
def quarantine(im,sha256):
    for k,m in META.items():
        if m['sha256']==sha256:return k,m['split']
    a=cv2.cvtColor(np.asarray(im),cv2.COLOR_RGB2BGR)
    d=cv2.dct(cv2.cvtColor(cv2.resize(a,(32,32),interpolation=cv2.INTER_AREA),cv2.COLOR_BGR2GRAY).astype('float32'))[:8,:8]
    ph=int.from_bytes(np.packbits(d>np.median(d)).tobytes(),'big')
    if any(m['split']!='full' and m.get('phash') and (int(m['phash'],16)^ph).bit_count()<=6 for m in META.values()):
        return None,'near_duplicate'
    return None,'upload'
def mask(im,ocr):
    output=im.copy();brush=ImageDraw.Draw(output)
    for l in ocr:
        if re.search('姓名|学号|准考证|学校|考号|座号|班级|考场|身份证|电话|[0-9]{7,}',l['text']):
            x,y=zip(*l['quad']);brush.rectangle((min(x),min(y),min(im.width,max(x)+im.width*.18),max(y)),fill='#333333')
            l['text']='[已遮盖]'
    return output
@app.post('/api/recognize')
def recognize(key:str=Form(''),file:UploadFile|None=File(None)):
    if file:
        data=file.file.read(20_000_001)
        if len(data)>20_000_000:raise HTTPException(413)
    elif key in examples:data=(SRC/f'{key}.jpg').read_bytes()
    else:raise HTTPException(400,'请选择样本或图片')
    try:
        im=Image.open(io.BytesIO(data))
        if im.width*im.height>30000000:raise ValueError()
        im=ImageOps.exif_transpose(im).convert('RGB')
    except Exception:raise HTTPException(400,'图片格式或尺寸不支持')
    h=hashlib.sha256(data).hexdigest();source,split=quarantine(im,h)
    uid=uuid.uuid4().hex;p=runtime/uid;p.mkdir(mode=0o700)
    (p/'original').write_bytes(data)
    im.save(p/'page.png')
    route=read(state)
    tag=route['canary'] if route['canary'] and int(h[:8],16)%100<route['percent'] else route['active']
    pred=engine.parse(tag,p/'page.png')
    put(p/'raw.json',pred,True)
    mask(im,pred['lines']).save(p/'masked.jpg',quality=95)
    pred.update(uid=uid,source=source,split=split,sha=h,deployment=route['deployment'],modelHash=[sha(x) for x in paths(tag)],snapshot=sha(p/'raw.json'),created=time.time())
    put(p/'page.json',pred,True)
    log('recognition',dict(uid=uid,model=tag,source=source,split=split))
    return pred
class Feedback(BaseModel):
    uid:str
    kind:str
    comment:str=Field('',max_length=500)
priorities={'正确':0,'题目合并':4,'漏检':5,'误检':2,'边界偏差':3,'文字错误':2,'题目拆分':4,'其他':1}
def as_label(s):return prelabel(s['width'],s['height'],s['boxes'],s['lines'],s['tag'])
@app.post('/api/feedback')
def feedback(v:Feedback):
    if v.kind not in priorities:raise HTTPException(400)
    p=known(v.uid);s=read(p/'page.json')
    if sha(p/'original')!=s['sha'] or sha(p/'raw.json')!=s['snapshot']:raise HTTPException(409,'快照校验失败')
    key=digest([s['sha'],s['modelHash'],s['boxes'],[(q['quad'],q['text']) for q in s['lines']],v.kind])
    f=events/(key+'.json')
    with lock:
        event=read(f) if f.exists() else dict(key=key,uid=v.uid,source=s['source'],kind=v.kind,model=s['tag'],created=time.time(),status='queued',comments=[],count=0,task=None)
        event['count']+=1;event['time']=time.time()
        event['priority']=priorities[v.kind]*10+min(5,event['count'])
        if v.comment:event['comments'].append(v.comment)
        if s['split'] not in ['full','upload']: event['status']='audit'
        elif v.kind=='正确': event['status']='correct'
        put(f,event)
        if event['status']=='queued':
            pid=project('课堂复核')
            payload=dict(data=dict(image=APP+'/asset/'+v.uid,key=s['source'] or 'external',uid=v.uid,feedback=key,note=f"{s['tag']} · {v.kind} · {v.comment}"),predictions=[as_label(s)])
            try:
                existing=api('GET',f'projects/{pid}/export?exportType=JSON&download_all_tasks=true') if api('GET',f'projects/{pid}')['task_number'] else []
                found=next((e['id'] for e in existing if e['data'].get('feedback')==key),None)
                event.update(project=pid,task=found or api('POST',f'projects/{pid}/import?return_task_ids=true',[payload])['task_ids'][0],status='pending')
                put(f,event)
            except Exception:
                raise HTTPException(503,'本机已留存，标注服务暂不可用，请重试')
        log('feedback',dict(key=key,uid=v.uid,task=event['task'],status=event['status']))
        return event
@app.get('/health')
def health():return {'status':'UP','model_class':'PaperMind'}
@app.post('/setup')
def setup():return {'model_version':read(state)['active']}
@app.post('/predict')
def predict(data:dict):
    out=[]
    for task in data.get('tasks',[]):
        d=task['data'];uid=d.get('uid')
        if uid:
            p=known(uid)
            s=engine.parse(read(state)['active'],p/'page.png')
            mask(Image.open(p/'page.png'),s['lines'])
        else:
            k=d.get('key');check_train(k)
            s=engine.parse(read(state)['active'],SRC/f'{k}.jpg')
        out.append(as_label(s))
    log('ml-predict',dict(tasks=len(out)))
    return {'results':out}
@app.post('/webhook')
def webhook():return {'status':'accepted'}
