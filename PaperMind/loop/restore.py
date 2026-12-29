"""Attach an authorized ExamOCRBench copy or use the pinned source, without overwriting original pages."""
import argparse,shutil,subprocess,sys,re
from loop.common import *
from papermind.document import digest as gt_digest
SAMPLES='046 049 050 051 053 054 057 061 067 073 402 042 044 047 048 052 065 071 078 082 031'.split()

def mount(src,dst):
    if dst.exists():
        if not src.samefile(dst) and sha(dst)!=sha(src):raise ValueError(f'Existing file mismatch: {dst}')
        return
    dst.parent.mkdir(parents=True,exist_ok=True)
    shutil.copy2(src,dst)

def restore_transcripts():
    """Resolve label offsets against the authorized copy. Keep the 33 local correction records."""
    rows=[];cache={};by_page={}
    index=read(O/'line-index.json')
    for entry in index['records']:
        r=entry.copy();k=r['page']
        if 'offset' in r:
            if k not in cache:cache[k]=[re.sub(r'\s+','',e.get('text') or '') for e in annotations(k)]
            i,start,length=r.pop('offset');r['text']=cache[k][i][start:start+length]
        rows.append(r)
        if r['split']=='train':by_page.setdefault(k,[]).append(r)
    if digest(rows)!=index['sha']:raise ValueError('Alignment mismatch')
    put(RUN/'rec/labels.json',rows,True)
    for v in (O/'revisions').glob('[0-9]*'):
        k=v.name;labels=by_page.get(k,[])
        put(v/'lines.json',labels,True)
        (v/'rec.txt').write_text(''.join(f"{k}/{r['id']}.png\t{r['text']}\n" for r in labels))
    for tag in TAGS+['L1']:
        folder=O/tag
        if folder.exists():(folder/'rec.txt').write_text(''.join((O/'revisions'/r['page']/'rec.txt').read_text() for r in read(folder/'dataset.json')['pages']))

def restore(source=None,download=False,demo=False):
    if download:
        subprocess.run([sys.executable,'scripts/fetch_parquet.py'],cwd=ROOT,check=True)
    source=source.resolve() if source else ROOT
    pages=SAMPLES if demo else keys('full')+keys('val')+keys('test')
    for k in pages:
        img=source/f'data/math/{k}.jpg';ann=img.with_suffix('.json')
        if sha(img)!=META[k]['sha256'] or gt_digest(read(ann)['gt'])!=META[k]['annotation']:
            raise ValueError('Source page or annotation differs: '+k)
        for p in [img,ann]:mount(p,SRC/p.name)
    print('Verified',len(pages),'source pages',flush=True)
    if demo:return
    mount(source/'data/math/task2.jsonl',SRC/'task2.jsonl')
    if (O/'line-index.json').is_file():restore_transcripts()
    # Features and line geometry are optional on a new host. Never import a fitted model here.
    for k in pages:
        for f in [Path(f'data/features/{k}.npz'),Path(f'artifacts/comparison/cold/lines/{k}.json')]:
            if (source/f).is_file():mount(source/f,ROOT/f)
    def paddle(*argv):subprocess.run([ROOT/'.ocr/bin/python','-m',*argv],cwd=ROOT,check=True)
    if any(not (ROOT/f'data/features/{k}.npz').exists() for k in pages):paddle('scripts.cache_lines','0','1')
    if any(not (ROOT/f'data/features/{k}.npz').exists() for k in pages):raise RuntimeError('Incomplete line features')
    for side,ks in [('dev',keys('full')+keys('val')),('test',keys('test'))]:
        if any(not (RUN/f'cold/lines/{k}.json').exists() for k in ks):paddle('scripts.decode_math','cold',side)
    if not all((O/f'boxes/{k}.json').is_file() for k in keys('full')):
        subprocess.run([sys.executable,'-m','loop.cache'],cwd=ROOT,check=True)
    # Recreate relative training links. Held-out pages cannot be referenced.
    for tag in TAGS+['L1']:
        folder=O/tag
        if not (folder/'dataset.json').exists():continue
        for row in read(folder/'dataset.json')['pages']:
            k=row['page'];check_train(k);rev=O/'revisions'/k
            if sha(rev/'labels.txt')!=row['det'] or sha(rev/'lines.json')!=row['rec']:raise ValueError('Bad revision '+k)
            for src,dest in [(SRC/f'{k}.jpg',folder/f'images/{k}.jpg'),(rev/'labels.txt',folder/f'labels/{k}.txt')]:
                dest.parent.mkdir(exist_ok=True)
                if not dest.exists():dest.symlink_to(os.path.relpath(src,dest.parent))
    # Restore cropped line images for the PaddleOCR training lists from verified local pages.
    from papermind.geometry import rectify
    import cv2
    for rev in sorted((O/'revisions').glob('[0-9]*')):
        k=rev.name;check_train(k);im=None;ls=lines(k)
        for row in read(rev/'lines.json'):
            dest=rev/(row['id']+'.png')
            if dest.exists():continue
            if im is None:im=cv2.imread(str(SRC/f'{k}.jpg'),cv2.IMREAD_COLOR|cv2.IMREAD_IGNORE_ORIENTATION)
            if not cv2.imwrite(str(dest),rectify(im,ls[int(row['id'].split('-')[1])]['quad'])):raise OSError(dest)
    print('Ready for fresh R1 reconstruction or approved feedback training.')
if __name__=='__main__':
    ap=argparse.ArgumentParser()
    g=ap.add_mutually_exclusive_group();g.add_argument('--from-root',type=Path);g.add_argument('--download',action='store_true')
    ap.add_argument('--demo',action='store_true',help='only attach the 20 demonstration pages and 1 warmup page')
    args=ap.parse_args();restore(args.from_root,args.download,args.demo)
