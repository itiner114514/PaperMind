"""Regression checks for first box to submit. No live writes."""
import numpy as np
import pytest
from loop import human
from loop.connector import region
from loop.common import read

def sample():
    first=region("s",[10,10,50,60],0,100,100)[0]
    return dict(id=223,project=3,data=dict(key='2314'),predictions=[],drafts=[],annotations=[dict(id=222,result=[first],lead_time=456.12,was_cancelled=False,created_at=None,draft_created_at=None)])

def stats(t,monkeypatch,tmp_path):
    monkeypatch.setattr(human,'O',tmp_path)
    monkeypatch.setattr(human,'api',lambda *args:[t])
    monkeypatch.setattr(human,'truth',lambda k:np.array([[100,100,500,600,0.]]))
    human.measure({'纯手工计时':{'project':3,'pages':['2314']}})
    return read(tmp_path/'human-results.json')['纯手工计时']

def test_old_page_load_does_not_count(monkeypatch,tmp_path):
    result=stats(sample(),monkeypatch,tmp_path)
    assert result['finished']==0
    assert result['legacy'][0]['page_seconds']==456.12

def test_first_box_only_and_no_duplicates(monkeypatch,tmp_path):
    from loop import timing
    task=sample()
    a=timing.payload(task,[dict(x=10,y=10,w=40,h=50,c=0)],100,100,'draw',41000,46500)
    assert a['lead_time']==5.5
    a.update(id=318,was_cancelled=False)
    task['annotations'].append(a)
    res=stats(task,monkeypatch,tmp_path)
    assert res['finished']==1 and res['rows'][0]['seconds']==5.5 and res['rows'][0]['miss']==0
    assert len(res['legacy'])==1 and res['rows'][0]['repeated']
    task['annotations'].append(dict(a,id=319))
    assert stats(task,monkeypatch,tmp_path)['finished']==0

def test_timing_does_not_fake_an_edit():
    from loop import timing
    t=sample()
    for params in [('open',100,120),('draw',130,120),('draw',0,122),('unchanged',0,122)]:
        with pytest.raises(ValueError):
            timing.payload(t,[dict(x=0,y=0,w=12,h=17,c=1)],100,100,*params)
    with pytest.raises(ValueError):
        timing.payload(t,[dict(x=80,y=0,w=40,h=20,c=0)],100,100,'draw',100,200)

def test_prelabel_checked_without_changes_is_not_zero_seconds(monkeypatch,tmp_path):
    from loop import timing
    task=sample()
    task['predictions']=[dict(id=1,model_version='D0',result=task['annotations'][0]['result'])]
    boxes=timing.rectangles(task)
    record=timing.payload(task,boxes,100,100,'unchanged',0,5000)
    assert record['parent_prediction']==1
    task['annotations']=[dict(record,id=1)]
    result=stats(task,monkeypatch,tmp_path)
    assert result['finished']==1 and result['timed']==0
    assert result['rows'][0]['seconds'] is None and result['rows'][0]['miss']==0
    with pytest.raises(ValueError):
        timing.payload(task,[dict(boxes[0],c=1)],100,100,'unchanged',0,5000)
    # Native edits with a retained meta object must never pass as unchanged.
    assert timing.clock_record(dict(record,lead_time=10)) is None
