"""Train CTC columns from exported task transcriptions with fixed PP-OCRv5 features."""
from loop.common import *
from scripts.train_rec import train
import numpy as np,sys
def run(tag):
    v=O/tag;out=v/'rec'; lab=out/'labels.json'
    if (out/'sealed.json').exists():return
    def sampler(rec):
        records=[]
        for r in read(v/'dataset.json')['pages']:
            k=r['page'];check_train(k)
            p=O/f'revisions/{k}/lines.json'
            assert sha(p)==r['rec']
            records+=read(p)
        records+=[r for r in read(RUN/'rec/labels.json') if r['split']=='val']
        assert all(r['page'] in keys('val') for r in records if r['split']=='val')
        put(lab,records,True)
        samples=[]
        from itertools import groupby
        for k,g in groupby(records,key=lambda r:r['page']):
            with np.load(O/'revisions'/k/'features.npz' if k.startswith('rev') else ROOT/f'data/features/{k}.npz') as z:
                samples.extend((r,z[r['id'].split('-')[-1]]) for r in g)
        return samples
    cfg=read(PLAN)['train']
    head=paths(prev(tag))[1]
    print('CTC',tag,flush=True)
    train(out=out,label_file=lab,sampler=sampler,head=head,steps=cfg['ocr_steps'],interval=cfg['ocr_interval'])
    put(out/'sealed.json',dict(parent=sha(head),weights=sha(out/'best.pdparams'),dataset=sha(v/'dataset.json'),code=sha(Path(__file__)),training=sha(ROOT/'scripts/train_rec.py')),True)
if __name__=='__main__':
    for tag in sys.argv[1:] or TAGS[1:]:run(tag)
