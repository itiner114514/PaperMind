"""Shared immutable artifacts. Staging files are atomically replaced."""
from pathlib import Path
import json,os,uuid,hashlib,time
from scripts.math_split import ROOT, SRC, RUN, LOCK, read, keys, annotations, sha
from papermind.pipeline import LAYOUT, HEAD, LABELS
O=ROOT/'artifacts/loop'
O.mkdir(parents=True,exist_ok=True)
PLAN=O/'plan.json'
TAGS=['D0']+[a+str(r) for r in range(1,4) for a in ('R','F')]
META={r['key']:r for r in read(LOCK)['pages']}
def put(p,obj,lock=False):
    p.parent.mkdir(exist_ok=True,parents=True)
    if lock and p.exists():
        if read(p)!=obj:raise RuntimeError(f'Immutable file differs: {p}')
        return
    temp=p.with_name(p.name+'.'+uuid.uuid4().hex+'.tmp')
    temp.write_text(json.dumps(obj,ensure_ascii=False,sort_keys=True,indent=1,allow_nan=False))
    temp.replace(p)
def digest(obj):
    return hashlib.sha256(json.dumps(obj,sort_keys=True,ensure_ascii=False,separators=(',',':')).encode()).hexdigest()
def paths(tag):
    if tag=='D0':return LAYOUT,HEAD
    return O/tag/'detector.pt',O/tag/'rec/best.pdparams'
def prev(tag):
    if tag.startswith("A"): return read(O/tag/'dataset.json')['parent']
    return 'D0' if tag[1]=='1' else tag[0]+str(int(tag[1])-1)
def check_train(k):
    if k.startswith('rev'):
        revision=read(O/'revisions'/k/'origin.json')
        if revision['split'] not in ['full','upload'] or not revision['approved']:raise ValueError('not approved')
        if revision['source']:check_train(revision['source'])
        return
    m=META[k]
    if m['split']!='full' or any(x['group']==m['group'] and x['split'] in ['test','val'] for x in META.values()):raise ValueError('Blocked split: '+k)
def raw(k):
    row=read(O/f'boxes/{k}.json')
    return row['width'],row['height'],[b for b in row['boxes'] if b[4]>=.25]
def lines(k):
    return read(RUN/f'cold/lines/{k}.json')['lines']
