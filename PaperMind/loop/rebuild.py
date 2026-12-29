"""Rebuild R1 in a new, isolated tree using the sealed code, data version and training configuration.
Restore original page rasters from a local authorized copy; never reuse fitted R1 weights for training.
"""
from loop.common import *
import subprocess,shutil,sys
def prepare(target):
    target.mkdir(parents=True,exist_ok=False)
    def copy(p,dst=None):
        f=target/(dst or p.relative_to(ROOT));f.parent.mkdir(exist_ok=True,parents=True);shutil.copy2(p,f)
    for lib in ['papermind','scripts','vendor']:
        shutil.copytree(ROOT/lib,target/lib,ignore=shutil.ignore_patterns('*.pyc','__pycache__'))
    for d in ['.venv','.ocr']:(target/d).symlink_to(ROOT/d,target_is_directory=True)
    for src in (O/'source').glob('*.py'):copy(src,'loop/'+src.name)
    for p in [ROOT/'models/PP-OCRv5_mobile_rec_pretrained.pdparams',PLAN,LOCK,LAYOUT,HEAD,O/'R1/dataset.json']:copy(p)
    ds=read(O/'R1/dataset.json');cfg=read(PLAN)
    assert sha(PLAN)==ds['selection'] and sha(LOCK)==cfg['split']
    assert sha(target/'loop/fit.py')==read(O/'R1/fit.json')['code']
    assert sha(target/'loop/ctc.py')==read(O/'R1/rec/sealed.json')['code']
    assert [r['page'] for r in ds['pages']]==cfg['sets']['R1']
    for row in ds['pages']:
        k=row['page'];check_train(k)
        copy(O/f'revisions/{k}/labels.txt',f'artifacts/loop/R1/labels/{k}.txt')
        copy(O/f'revisions/{k}/lines.json')
    for k in set(cfg['sets']['R1']+keys('test')+[r['page'] for r in read(RUN/'rec/labels.json') if r['split']=='val']):
        assert sha(SRC/(k+'.jpg'))==META[k]['sha256']
        copy(SRC/(k+'.jpg'));copy(ROOT/f'data/features/{k}.npz')
        if k in keys('test'):
            copy(SRC/(k+'.json'));copy(RUN/f'cold/lines/{k}.json')
    put(target/'artifacts/comparison/rec/labels.json',[r for r in read(RUN/'rec/labels.json') if r['split']=='val'])
    put(target/'identity.json',dict(data=sha(O/'R1/dataset.json'),config=cfg['train'],code={str(p.relative_to(target)):sha(p) for lib in ('papermind','scripts','loop') for p in (target/lib).glob('*.py')}))
def run(target):
    prepare(target)
    def call(args):subprocess.run(args,cwd=target,check=True)
    call(['.venv/bin/python','-m','loop.fit','R1'])
    call(['.ocr/bin/python','-m','loop.ctc','R1'])
    call(['.venv/bin/python','-c',"from loop.score import ocr,detect; ocr('test',['R1']); detect('test',['R1'])"])
    r=target/'artifacts/loop/R1'
    t=read(r/'test.json');old=read(O/'R1/test.json')
    delta=dict(mAP50=t['mAP50']-old['mAP50'],text=t['text']-old['text'])
    summary=dict(training=read(r/'fit.json'),original=old,rebuild=t,delta=delta,identity=read(target/'identity.json'))
    put(O/'rebuild.json',summary)
    print('DELTA',delta)
if __name__=='__main__':run(Path(sys.argv[1]).resolve())
