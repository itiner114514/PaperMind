"""Non-destructive checks on data separation, page budgets, executable contracts and live endpoints."""
from loop.common import *
from loop.connector import session,api,APP,project
from loop.replay import replay
import pytest
def test_split_and_quota():
    p=read(PLAN)
    assert len(p['pool'])==306
    assert set(keys('cold')).isdisjoint(p['pool'])
    assert all(META[k]['split']=='full' for k in p['pool'])
    for a in 'RF':
        last=keys('cold')
        for r in range(1,4):
            ids=p['sets'][a+str(r)]
            assert ids[:-40]==last and len(set(ids))==30+r*40
            last=ids
    for k in ['402','031']:
        with pytest.raises(ValueError):check_train(k)
def test_training_contract():
    for t in TAGS[1:]:
        v=O/t;d=read(v/'dataset.json')
        y=read(v/'fit.json');h=read(v/'rec/sealed.json')
        assert paths(prev(t))[0].is_file()
        assert y['parent']==sha(paths(prev(t))[0]) and h['parent']==sha(paths(prev(t))[1])
        assert y['dataset']==h['dataset']==sha(v/'dataset.json')
        assert y['steps']==len(d['pages'])
        assert y['weights']==sha(paths(t)[0]) and h['weights']==sha(paths(t)[1])
        assert [r['page'] for r in d['pages']]==read(PLAN)['sets'][t]
def test_replay():
    replay()
    assert abs(read(O/'rebuild.json')['delta']['mAP50'])<1e-6
def test_status():
    s=session.get(APP+'/api/status').json()
    assert s['project']==project('课堂复核')
    assert s['route']['active'] in s['eligible']
    assert session.get(APP+'/asset/invalid').status_code==404
    assert session.post(APP+'/api/deploy',json={'model':'invalid'}).status_code==409
    assert session.post(APP+'/api/recognize',data={'key':'invalid'}).status_code==400
    assert session.post(APP+'/api/feedback',headers={'Origin':'https://example.invalid'},json={}).status_code==403
def test_task_and_quarantine():
    f=read(O/'feedback.json')
    a=api('GET','tasks/'+str(f['task']))
    assert a['data']['key']==f['source'] and len(a['annotations'])==1
    assert len(a['predictions'][0]['result'])==f['prelabels']>0
    assert read(O/'rollout.json')['audit']=='audit'
    assert read(O/'L1/dataset.json')['pages'][-1]['revision']==f['revision']
