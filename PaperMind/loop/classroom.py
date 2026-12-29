"""Local classroom editor. The workbench owns recognition, routing and feedback."""
import re, subprocess, sys, threading, uuid, time, shutil, json
from fastapi import FastAPI, Request, HTTPException, File, Form, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from starlette.middleware.trustedhost import TrustedHostMiddleware
from pydantic import BaseModel, Field
from PIL import Image
from loop.connector import APP, api, session, project, region, CN, prelabel, private
from loop.common import ROOT, O, SRC, META, lines, put, read, digest, sha, check_train
from loop.grow import revision

deck=ROOT.parent/'PaperMind-课堂短讲'/'离线演示'
runtime=private/'runtime'
guard=threading.RLock()
app=FastAPI(docs_url=None,redoc_url=None,openapi_url=None)
app.add_middleware(TrustedHostMiddleware,allowed_hosts=['127.0.0.1','localhost'])
app.mount('/web', StaticFiles(directory=deck/'web',check_dir=False),name='web')
app.mount('/editor', StaticFiles(directory=ROOT/'loop/editor'),name='editor')

@app.middleware('http')
async def local(req:Request,call_next):
    if req.method=='POST' and (req.headers.get('origin')!=str(req.base_url).rstrip('/') or req.headers.get('x-papermind')!='review'):
        return JSONResponse({'detail':'仅接受本机校正页提交'},403)
    res=await call_next(req)
    res.headers['Cache-Control']='no-store'
    res.headers['Referrer-Policy']='no-referrer'
    res.headers['Content-Security-Policy']="frame-ancestors 'self' file: http://127.0.0.1:18082 http://localhost:18082"
    return res

@app.get('/health')
def health():return {'status':'UP','app':'classroom'}

@app.get('/demo')
def demo():return FileResponse(deck/'PaperMind.html')

@app.get('/')
def editor():return FileResponse(ROOT/'loop/editor/review.html')

def work(path,**kwargs):
    try:r=session.request('POST' if kwargs else 'GET',APP+'/api/'+path,timeout=155,**kwargs)
    except Exception:raise HTTPException(503,'请先启动本机识别工作台')
    if not r.ok:raise HTTPException(r.status_code,'工作台请求失败，请检查图片、识别服务和标注服务')
    return r.json()

@app.get('/status')
def status():
    s=work('status')
    return {k:s[k] for k in ('tasks','examples','splits','route','pending','project')}

def original(uid):
    if not re.fullmatch('[a-f0-9]{32}',uid):raise HTTPException(404)
    p=runtime/uid
    if not (p/'page.json').exists():raise HTTPException(404,'识别记录不存在')
    s=read(p/'page.json')
    if s['uid']!=uid or sha(p/'original')!=s['sha'] or sha(p/'raw.json')!=s['snapshot']:
        raise HTTPException(409,'原始记录校验失败')
    return s

@app.get('/image/{uid}')
def image(uid:str):
    original(uid)
    return FileResponse(runtime/uid/'masked.jpg')

def page(s,result=None):
    w,h=s['width'],s['height']
    if result is None:result=prelabel(w,h,s['boxes'],s['lines'],s['tag'])['result']
    texts={r['id']:r['value']['text'][0] for r in result if r['type']=='textarea' and r['value'].get('text')}
    boxes=[]
    for r in result:
        if r['type']!='rectanglelabels':continue
        v=r['value']
        if v.get('rotation',0) or r.get('image_rotation',0):raise HTTPException(409,'旋转框请在 Label Studio 中查看')
        x,y=v['x'],v['y']
        boxes.append(dict(k=CN.index(v['rectanglelabels'][0]),xy=[round(max(0,min(100,a)),6) for a in [x,y,x+v['width'],y+v['height']]],text=texts.get(r['id'],'')))
    return dict(uid=s['uid'],tag=s['tag'],source=s['source'],split=s['split'],w=w,h=h,boxes=boxes)

@app.get('/page/{uid}')
def snapshot(uid:str):return page(original(uid))

@app.post('/recognize')
def recognize(key:str=Form(''),file:UploadFile|None=File(None)):
    if file:
        data=file.file.read(20_000_001)
        if len(data)>20_000_000:raise HTTPException(413,'图片不能超过 20 MB')
        return page(work('recognize',files={'file':('paper.jpg',data)}))
    return page(work('recognize',data={'key':key}))

class LivePrediction(BaseModel):
    kind:str
    bbox:tuple[float,float,float,float]
    confidence:float=Field(ge=0,le=1)

class Gallery(BaseModel):
    key:str
    mode:str
    boxes:list[LivePrediction]|None=Field(default=None,max_length=300)

@app.post('/gallery')
def gallery(v:Gallery):
    # Frozen gallery runs keep their own boxes. Never read truth as a prediction.
    tags={'primary':'融合模型','start':'V1','raw':'YOLO','free':'V7','live':'YOLO 实时'}
    data=json.loads((deck/'web/index.js').read_text().split('=',1)[1].strip().rstrip(';'))
    item=next((a for group in data.values() for a in group if a['id']==v.key),None)
    if not item or v.mode not in tags or (v.mode!='live' and v.mode not in item) or (v.mode=='live' and v.boxes is None):raise HTTPException(400,'该模型没有回放结果')
    k=item['id'];src=SRC/(k+'.jpg')
    if not src.exists() or sha(src)!=item['sha'] or META[k]['sha256']!=item['sha']:raise HTTPException(409,'试卷来源校验失败')
    from loop.service import mask
    uid=uuid.uuid4().hex;p=runtime/uid;p.mkdir(mode=0o700)
    shutil.copyfile(src,p/'original')
    img=Image.open(src).convert('RGB')
    ocr=[{j:r[j] for j in ('text','score','quad')} for r in lines(k)]
    predictions=[b.model_dump() for b in v.boxes] if v.mode=='live' else item[v.mode]['boxes']
    for row in predictions:
        x,y,r,b=row['bbox']
        if not (0<=x<r<=img.width and 0<=y<b<=img.height and row['kind'] in ['question','instruction','response_slot']):
            if v.mode=='live':raise HTTPException(400,'预测框坐标或类别无效')
    boxes=[[*a['bbox'],a['confidence'],['question','instruction','response_slot'].index(a['kind'])] for a in predictions]
    pred=dict(tag=tags[v.mode],width=img.width,height=img.height,boxes=boxes,lines=ocr)
    put(p/'raw.json',pred,True)
    mask(img,ocr).save(p/'masked.jpg',quality=95)
    pred.update(uid=uid,source=k,split=META[k]['split'],sha=item['sha'],modelHash=[digest(['gallery',v.mode,boxes])],snapshot=sha(p/'raw.json'),created=time.time())
    put(p/'page.json',pred,True)
    return page(pred)

def task_data(number):
    event=next((t for t in status()['tasks'] if t['task']==number),None)
    if not event or event['project']!=project('课堂复核'):raise HTTPException(404,'未找到本机复核任务')
    task=api('GET','tasks/'+str(number))
    d=task['data']
    if task['project']!=event['project'] or d.get('uid')!=event['uid'] or d.get('feedback')!=event['key']:
        raise HTTPException(409,'任务与识别快照不一致')
    ann=[a for a in task['annotations'] if not a.get('was_cancelled') and a.get('result')]
    return event,task,original(event['uid']),ann

def exported(s,a):
    k='rev'+digest([s['sha'],a['id'],a['result']])[:16]
    f=O/'revisions'/k/'meta.json'
    return read(f) if f.exists() else None

@app.get('/task/{number}')
def load_task(number:int):
    e,t,s,ann=task_data(number)
    return dict(page=page(s,ann[0]['result'] if ann else None),event=e,submitted=bool(ann),revision=exported(s,ann[0]) if len(ann)==1 else None)

class Report(BaseModel):
    uid:str
    kind:str
    comment:str=Field('',max_length=500)

@app.post('/report')
def report(v:Report):
    original(v.uid)
    return work('feedback',json=v.model_dump())

class Box(BaseModel):
    k:int=Field(ge=0,le=3)
    xy:tuple[float,float,float,float]
    text:str=Field('',max_length=1500)

class Edit(BaseModel):
    uid:str
    checked:bool
    boxes:list[Box]=Field(min_length=1,max_length=2000)

def validate(s,v):
    if not v.checked or s['uid']!=v.uid:raise HTTPException(409,'请核对任务并确认整页标注')
    results=[];w,h=s['width'],s['height']
    for i,b in enumerate(v.boxes):
        x,y,r,t=b.xy
        if not (0<=x<r<=100 and 0<=y<t<=100):raise HTTPException(400,'标注框超出图片')
        if b.k==3 and not b.text.strip():raise HTTPException(400,'文字行不能为空，请填写或删除')
        results.extend(region('e'+str(i),[x*w/100,y*h/100,r*w/100,t*h/100],b.k,w,h,b.text.strip() if b.k==3 else None))
    if not any(b.k<3 for b in v.boxes):raise HTTPException(400,'请保留至少一个版面框')
    if page(s,results)['boxes']==page(s)['boxes']:raise HTTPException(400,'尚未修正标注')
    return results

@app.post('/submit/{number}')
def submit(number:int,v:Edit):
    with guard:
        e,t,s,ann=task_data(number)
        if ann or e['status']!='pending':raise HTTPException(409,'该任务已有提交，请重新打开查看')
        if s['split'] not in ('full','upload'):raise HTTPException(403,'评估页仅供审计')
        if s['split']=='full':check_train(s['source'])
        result=validate(s,v)
        api('POST',f'tasks/{number}/annotations/',dict(result=result))
        return load_task(number)

@app.post('/export/{number}')
def export(number:int):
    with guard:
        e,t,s,ann=task_data(number)
        if len(ann)!=1 or s['split']!='full':raise HTTPException(409,'仅支持已复核的训练页')
        try:return revision(t)
        except Exception:raise HTTPException(503,'标注已保存，生成训练样本失败。请检查 OCR 服务后重试。')

jobs=runtime/'classroom-jobs'
@app.post('/train/{number}')
def train(number:int):
    with guard:
        e,t,s,ann=task_data(number)
        if len(ann)!=1 or s['split']!='full' or not exported(s,ann[0]):raise HTTPException(409,'需要先生成训练样本')
        check_train(s['source'])
        jobs.mkdir(exist_ok=True)
        for f in jobs.glob('A*.json'):
            j=read(f)
            if j['task']==number and j['state']!='failed':return j
            if j['state']=='running':raise HTTPException(409,'有一轮复训正在运行')
        parent=status()['route']['active']
        n=1
        while (O/f'A{n}').exists() or (jobs/f'A{n}.json').exists():n+=1
        tag=f'A{n}';f=jobs/(tag+'.json')
        job=dict(task=number,tag=tag,parent=parent,state='running')
        put(f,job)
        def run():
            try:
                with (jobs/(tag+'.log')).open('wb') as log:
                    subprocess.run([sys.executable,'-m','loop.grow',tag,parent,str(number)],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,check=True)
                gate=read(O/tag/'release.json')['gate']
                put(f,dict(job,state='done',gate=gate))
            except Exception:put(f,dict(job,state='failed'))
        threading.Thread(target=run,daemon=False).start()
        return job

@app.get('/job/{number}')
def job(number:int):
    found=[read(f) for f in sorted(jobs.glob('A*.json'),key=lambda f:f.stat().st_mtime,reverse=True)]
    return next((j for j in found if j['task']==number),None)
