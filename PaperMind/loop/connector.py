"""Only public HTTP interfaces. Predict and annotate are distinct operations."""
from loop.common import *
from loop.lsserver import credentials, private
import requests
LS='http://127.0.0.1:18081'
APP='http://127.0.0.1:18082'
session=requests.Session();session.trust_env=False
def api(method,path,payload=None):
    res=session.request(method,LS+'/api/'+path,headers={'Authorization':'Token '+credentials()['USER_TOKEN']},json=payload,timeout=150)
    if not res.ok:raise RuntimeError(f'{method} {path}: {res.status_code} {res.text[:350]}')
    return res.json() if res.content else None
XML='''<View><Header value="试卷版面与文字校对"/><Text name="note" value="$note"/><Image name="sheet" value="$image" zoom="true" zoomControl="true" rotateControl="false"/>
<RectangleLabels name="box" toName="sheet"><Label value="题目" background="#2586DD"/><Label value="说明" background="#D98710"/><Label value="答题区" background="#138263"/><Label value="文字行" background="#9858C7"/></RectangleLabels>
<TextArea name="transcript" toName="sheet" perRegion="true" editable="true" rows="2" placeholder="印刷文字行校正"/></View>'''
CN=['题目','说明','答题区','文字行']
def project(name):
    config=private/(name+'.json')
    if config.exists():return read(config)['project']
    t='PaperMind · '+name
    existing=api('GET','projects?page_size=100')['results']
    obj=next((e for e in existing if e['title']==t),None)
    if not obj:obj=api('POST','projects',dict(title=t,label_config=XML,show_collab_predictions=True))
    put(config,dict(project=obj['id']),True)
    return obj['id']
def region(uid,xy,cls,w,h,text=None,score=None):
    x,y,r,b=map(float,xy)
    x=max(0,x); y=max(0,y); r=min(r,w); b=min(b,h)
    if x>=r or y>=b:return []
    pos=dict(x=x*100/w,y=y*100/h,width=(r-x)*100/w,height=(b-y)*100/h,rotation=0)
    base=dict(id=uid,to_name='sheet',original_width=w,original_height=h,image_rotation=0)
    if score is not None:base['score']=float(score)
    results=[dict(base,from_name='box',type='rectanglelabels',value=dict(pos,rectanglelabels=[CN[cls]]))]
    if text:results.append(dict(base,from_name='transcript',type='textarea',value=dict(pos,text=[text])))
    return results
def prelabel(w,h,boxes,ocr,tag):
    results=[]
    for i,(*xy,score,cls) in enumerate(boxes):
        results+=region('b'+str(i),xy,int(cls),w,h,score=score)
    for i,line in enumerate(ocr):
        if not line['text'] or line['score']<.65:continue
        x,y=zip(*line['quad'])
        results+=region('l'+str(i),[min(x),min(y),max(x),max(y)],3,w,h,line['text'],line['score'])
    return dict(model_version=tag,score=sum(b[4] for b in boxes)/max(1,len(boxes)),result=results)
