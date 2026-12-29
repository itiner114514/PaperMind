"""Rehearse an independent release with an API-returned page, outside both selection arms."""
from loop.common import *
import subprocess
def cycle():
    from loop.fit import fit,extract
    from loop.score import detect,ocr,gate,seal
    from loop.engine import latency
    import collections
    f=read(O/'feedback.json')
    k=f['source'];check_train(k)
    assert f['model']=='D0' and k not in read(PLAN)['sets']['R3']+read(PLAN)['sets']['F3']
    meta=read(O/f'revisions/{k}/meta.json')
    assert meta['revision']==f['revision'] and f['task']==meta['task']
    tag='L1';v=O/tag;v.mkdir(exist_ok=True)
    rows=read(O/'D0/dataset.json')['pages']+[meta]
    ids=[r['page'] for r in rows]
    put(v/'accepted.json',dict(pages=ids,feedback=sha(O/'feedback.json'),origin='local API rehearsal, public reference'),True)
    put(v/'dataset.json',dict(name=tag,parent='D0',feedback=f,pages=rows,stats=dict(new=1,source={'self':0,'public':30,'online_public_replay':1},boxes=dict(sum((collections.Counter(x['boxes']) for x in rows),collections.Counter())),ocr=sum(x['lines'] for x in rows))),True)
    (v/'labels').mkdir(exist_ok=True);(v/'images').mkdir(exist_ok=True)
    for i in ids:
        for sub,src in [('labels',O/f'revisions/{i}/labels.txt'),('images',ROOT/f'data/benchmark/images/{i}.jpg')]:
            dst=v/sub/(i+src.suffix)
            if not dst.exists():dst.symlink_to(src)
    (v/'rec.txt').write_text(''.join((O/f'revisions/{i}/rec.txt').read_text() for i in ids))
    if not (v/'fit.json').exists():fit(tag,extract(ids))
    subprocess.run([ROOT/'.ocr/bin/python','-m','loop.ctc',tag],check=True)
    if not (v/'val.json').exists():
        ocr('val',[tag]);detect('val',[tag])
    g=gate(['D0',tag]);print(g,flush=True)
    put(v/'release.json',dict(seal([tag]),gate=g),True)
    if not (O/'latency-L1.json').exists():latency([tag],keys('val')[:6],'latency-L1')
if __name__=='__main__':cycle()
