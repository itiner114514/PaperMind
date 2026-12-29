"""Test staged rollout on a local-only route; no client traffic is claimed."""
from loop.accept import *
def release(model,p=100,back=False):
    x=post('deploy',json=dict(model=model,percent=p,rollback=back))
    print(x,flush=True)
    return x
def test():
    rows=[]
    if session.get(APP+'/api/status').json()['route']['active']!='D0':release('D0')
    bad=session.post(APP+'/api/deploy',json={'model':'unknown'})
    assert bad.status_code==409
    for pct in [10,50,100]:
        d=release('L1',pct)
        k=next(i for i in ['049','050','051','053','054','057','061','067','073'] if int(META[i]['sha256'][:8],16)%100<pct) if pct>=50 else '049'
        s=post('recognize',data={'key':k})
        expected='L1' if int(s['sha'][:8],16)%100<pct else 'D0'
        assert s['tag']==expected and s['deployment']==d['deployment']
        rows.append([d,k,s['tag'],s['uid']])
    b=release('',back=True)
    assert b['active']=='D0'
    old=post('recognize',data={'key':'046'})
    assert old['tag']=='D0'
    chosen=read(O/'frozen.json')['gate']['chosen']; final=release(chosen)
    check=post('recognize',data={'key':'402'})
    t=post('feedback',json=dict(uid=check['uid'],kind='其他',comment='锁定测试页隔离验收'))
    assert t['status']=='audit' and t['task'] is None
    put(O/'rollout.json',dict(routes=rows,rollback=b,rollback_uid=old['uid'],final=final,audit=t['status'],invalid=bad.status_code))
if __name__=='__main__':test()
