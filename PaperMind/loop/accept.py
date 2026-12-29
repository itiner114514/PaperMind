"""Agent-triggered integration run. No human annotation or timing is claimed."""
from loop.link import attach
from loop.roundtrip import *
def post(path,**kw):
    res=session.post(APP+'/api/'+path,timeout=180,**kw);res.raise_for_status();return res.json()
def run():
    pid=project('课堂复核');ml=attach(pid)
    f=private/'sample.json'
    if not f.exists():put(f,post('recognize',data={'key':'046'}))
    s=read(f);k=s['source'];check_train(k)
    assert k=='046' and k not in read(PLAN)['sets']['F3']+read(PLAN)['sets']['R3']
    v=dict(uid=s['uid'],kind='漏检',comment='自动验收 · 核对未匹配的题目框。按公开参考标注回放。')
    first=post('feedback',json=v);again=post('feedback',json=v)
    assert first['task']==again['task'] and again['count']==first['count']+1
    print('dedup',first['task'],again['count'],again['status'],flush=True)
    status=session.get(APP+'/api/status').json()
    r=api('POST',f'ml/{ml}/predict/test?random=true',{})
    print('prediction test',list(r),str(type(r.get('response'))),flush=True)
    row=api('GET',f"tasks/{first['task']}")
    assert row['data']['uid']==s['uid'] and row['predictions']
    if not row['annotations']:api('POST',f"tasks/{first['task']}/annotations/",dict(result=corrections(k),lead_time=0))
    data=api('GET',f'projects/{pid}/export?exportType=JSON&download_all_tasks=true')
    item=next(e for e in data if e['id']==first['task'])
    snapshot(k,item)
    after=session.get(APP+'/api/status').json()
    assert any(t['task']==item['id'] and t['status']=='reviewed' for t in after['tasks'])
    trace=dict(source=k,project=pid,task=first['task'],ml=ml,uid=s['uid'],model=s['tag'],snapshot=s['snapshot'],sha=s['sha'],predicted=len(s['boxes']),lines=len(s['lines']),prelabels=len(row['predictions'][0]['result']),count=again['count'],before=status['pending'],after=after['pending'],review='automated public reference',revision=read(O/f'revisions/{k}/meta.json')['revision'])
    put(O/'feedback.json',trace);print(trace)
if __name__=='__main__':run()
