"""First rectangle action to Submit. Only public Label Studio REST endpoints are used."""
from pathlib import Path
from threading import RLock
from uuid import NAMESPACE_URL, uuid5
import math
import time

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse, FileResponse, PlainTextResponse
from starlette.middleware.trustedhost import TrustedHostMiddleware
from loop.connector import APP, CN, api, region
from loop.common import O, read, digest

HOST = 'http://127.0.0.1:18083'
VERSION = 'box-action-v1'
METHODS = {'draw','move','resize','label','delete'}
BASE = Path(__file__).resolve().parent
lock = RLock()

def rectangles(task):
    preds = task['predictions']
    if not preds:
        return []
    if len(preds)!=1 or preds[0]['model_version']!='D0':
        raise ValueError('预标注版本不匹配')
    out=[]
    for r in preds[0]['result']:
        if r['type']=='rectanglelabels' and r['value']['rectanglelabels'][0] in CN[:3]:
            v=r['value']
            out.append(dict(x=v['x'],y=v['y'],w=v['width'],h=v['height'],c=CN.index(v['rectanglelabels'][0])))
    return out

def payload(task, boxes, width, height, first, start, end):
    """Times are epoch milliseconds of the initial effective gesture and Submit click."""
    if type(start)!=int or type(end)!=int or end<=0 or not isinstance(boxes,list) or not 0<len(boxes)<=1000:
        raise ValueError('缺少有效的框或时间')
    if first=='unchanged':
        if start!=0 or not task['predictions'] or boxes!=rectangles(task):
            raise ValueError('只允许完整保留原预标注时选择未改框')
        elapsed=0
    else:
        if first not in METHODS or not 0<start<end:
            raise ValueError('尚未产生有效框操作')
        elapsed=(end-start)/1000
    result=[]
    for i,b in enumerate(boxes):
        x,y,w,h,c=(b[k] for k in ('x','y','w','h','c'))
        if (type(c)!=int or c not in range(3) or not all(type(n) in (float,int) and math.isfinite(n) for n in (x,y,w,h))
            or x<0 or y<0 or w<=0 or h<=0 or x+w>100.000001 or y+h>100.000001):
            raise ValueError('框的范围或类别有误')
        result+=region('pm'+str(i),[x*width/100,y*height/100,(x+w)*width/100,(y+h)*height/100],c,width,height)
    if len(result)!=len(boxes):
        raise ValueError('区域尺寸有误')
    # Keep the definition and endpoints with the exported annotation, independently of lead_time.
    result[0]['meta']={'papermind_clock':dict(version=VERSION,first=first,start_ms=start,end_ms=end)}
    obj=dict(result=result,lead_time=elapsed,unique_id=str(uuid5(NAMESPACE_URL,f'papermind:{VERSION}:{task["project"]}:{task["id"]}:{end}')))
    if task['predictions']:
        obj['parent_prediction']=task['predictions'][0]['id']
    return obj

def clock_record(a):
    result=a.get('result') or []
    if not result:return None
    clock=(result[0].get('meta') or {}).get('papermind_clock')
    if not isinstance(clock,dict) or clock.get('version')!=VERSION:return None
    s,e,action=clock.get('start_ms'),clock.get('end_ms'),clock.get('first')
    if type(s)!=int or type(e)!=int or e<=0:return None
    if action=='unchanged' and s==0 and a.get('lead_time')==0:return dict(first=action,seconds=None)
    if action not in METHODS or not 0<s<e:return None
    # An update in the standard editor adds page time. Do not silently turn this into an action time.
    if abs(float(a.get('lead_time') or 0)-(e-s)/1000)>.001:return None
    return dict(first=action,seconds=(e-s)/1000)

def load_task(tid):
    if not (O/'human-protocol.json').exists():raise HTTPException(409,'尚未准备实验任务')
    cfg=read(O/'human-protocol.json')
    t=api('GET',f'tasks/{tid}')
    name=next((n for n,c in cfg.items() if c['project']==t['project'] and t['data'].get('key') in c['pages']),None)
    if not name or bool(t['predictions'])!=(name=='预标注计时'):
        raise HTTPException(404,'仅限人工计时项目')
    return t,name

def snapshot(t,name):
    key=t['data']['key']
    if not str(key).isdigit():raise ValueError('页号有误')
    active=[a for a in t['annotations'] if not a.get('was_cancelled')]
    recorded=[clock_record(a) for a in active if clock_record(a)]
    boxes=rectangles(t)
    return dict(id=t['id'],key=key,arm=name,image=APP+'/asset/'+key,boxes=boxes,
        previous=len(active),drafts=len(t.get('drafts') or []),saved=recorded[0] if recorded else None,
        rev=digest([VERSION,t['project'],t['id'],key,boxes,[(a.get('id'),a.get('updated_at')) for a in active]]))

app=FastAPI(docs_url=None,redoc_url=None,openapi_url=None)
app.add_middleware(TrustedHostMiddleware,allowed_hosts=['127.0.0.1','localhost'])

@app.middleware('http')
async def local(request:Request, call_next):
    if request.method!='GET' and (request.headers.get('origin')!=HOST or request.headers.get('content-type','').split(';')[0]!='application/json'):
        return PlainTextResponse('请从本机计时页提交',status_code=403)
    response=await call_next(request)
    response.headers.update({'Cache-Control':'no-store','X-Frame-Options':'DENY','Referrer-Policy':'no-referrer'})
    return response

@app.get('/health')
def health():return {'status':'UP','timer':VERSION}

@app.get('/')
def dashboard():
    if not (O/'human-protocol.json').exists():
        return PlainTextResponse('请先完成数据准备并运行「人工标注实验.command」。')
    from loop.human_sheet import build
    with lock:return HTMLResponse(build(save=False))

@app.get('/task/{tid}')
def view(tid:int):return FileResponse(BASE/'timing.html')

@app.get('/timing.js')
def script():return FileResponse(BASE/'timing.js',media_type='text/javascript')

@app.get('/api/page/{tid}')
def get_page(tid:int):return snapshot(*load_task(tid))

@app.post('/api/page/{tid}')
def save(tid:int, data:dict):
    from loop.common import raw
    with lock:
        task,arm=load_task(tid)
        page=snapshot(task,arm)
        if page['saved'] or page['rev']!=data.get('rev'):
            raise HTTPException(409,'该任务已有新提交，请返回清单查看，原记录已保留。')
        try:
            w,h,_=raw(page['key'])
            obj=payload(task,data['boxes'],w,h,data['first'],data['start'],data['end'])
            if data['end']>time.time()*1000+5000:raise ValueError('请检查系统时钟')
        except (KeyError,TypeError,ValueError) as exc:
            raise HTTPException(422,'标注或计时无效，请检查框和时间。') from exc
        # Append instead of overwriting old submissions. Retrying after a timeout is idempotent.
        a=api('POST',f'tasks/{tid}/annotations/',obj)
        return dict(id=a['id'],seconds=obj['lead_time'] if data['first']!='unchanged' else None)
