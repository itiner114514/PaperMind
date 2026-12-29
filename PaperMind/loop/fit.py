"""Fine-tune only the YOLO Detect head on fixed neck features. BatchNorm statistics stay frozen."""
from loop.common import *
import numpy as np,cv2,torch,random,sys,copy
from ultralytics import YOLO
from ultralytics.cfg import get_cfg
from ultralytics.utils.nms import non_max_suppression
from concurrent.futures import ThreadPoolExecutor
DEVICE='mps' if torch.backends.mps.is_available() else ('cuda' if torch.cuda.is_available() else 'cpu')
cfg=read(PLAN)['train']
SIDE=cfg['size']
def raster(k):
    a=cv2.imread(str(O/'revisions'/k/'page.jpg' if k.startswith('rev') else SRC/f'{k}.jpg'),cv2.IMREAD_COLOR|cv2.IMREAD_IGNORE_ORIENTATION)
    h,w=a.shape[:2]
    ratio=SIDE/max(h,w)
    W,H=round(w*ratio),round(h*ratio)
    l,t=(SIDE-W)//2,(SIDE-H)//2
    image=np.full((SIDE,SIDE,3),114,np.uint8)
    image[t:t+H,l:l+W]=cv2.resize(a,(W,H))[:,:,::-1]
    return image,(W,H,l,t)
def inp(xs):
    return torch.from_numpy(np.stack(xs)).permute(0,3,1,2).contiguous().to(DEVICE).float()/255
def extract(ids):
    net=YOLO(LAYOUT).model.float().eval().to(DEVICE)
    cache={}
    def grab(m,args): cache['x']=args[0]
    handle=net.model[-1].register_forward_pre_hook(grab)
    with torch.no_grad(),ThreadPoolExecutor(3) as pool:
        for i in range(0,len(ids),5):
            ks=ids[i:i+5]
            images,meta=zip(*pool.map(raster,ks))
            net(inp(images))
            f=[x.half().cpu() for x in cache.pop('x')]
            for j,k in enumerate(ks):cache[k]=([v[j] for v in f],meta[j])
            if i%50==0:print('features',i,len(ids),flush=True)
    handle.remove()
    return cache
def tensor(cache,ks):
    return [torch.stack([cache[k][0][j] for k in ks]).to(DEVICE).float() for j in range(3)]
def fit(tag,cache):
    out=O/tag
    if (out/'fit.json').exists():return
    rows=read(out/'dataset.json')['pages']
    ids=[r['page'] for r in rows]
    assert ids==(read(out/'accepted.json')['pages'] if tag[0] in 'LA' else read(PLAN)['sets'][tag])
    targets={}
    for r in rows:
        k=r['page'];check_train(k)
        file=out/f'labels/{k}.txt'
        assert sha(file)==r['det']
        W,H,l,t=cache[k][1]
        a=np.loadtxt(file,ndmin=2)
        a[:,1:]=(a[:,1:]*[W,H,W,H]+[l,t,0,0])/SIDE
        targets[k]=a
    seed=cfg['seed']+int(tag[1])
    torch.manual_seed(seed);np.random.seed(seed);random.seed(seed)
    parent=paths(prev(tag))[0]
    obj=YOLO(parent)
    model=obj.model.float().to(DEVICE)
    model.args=get_cfg()
    model.eval().requires_grad_(False)
    head=model.model[-1]
    head.train()
    for n,p in head.named_parameters():p.requires_grad_('dfl' not in n)
    for m in head.modules():
        if isinstance(m,torch.nn.BatchNorm2d):m.eval()
    params=[x for x in head.parameters() if x.requires_grad]
    lossfn=model.init_criterion()
    optimizer=torch.optim.AdamW(params,lr=cfg['lr'],weight_decay=.01)
    bs=cfg['batch']
    scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,cfg['epochs']*((len(ids)+bs-1)//bs),eta_min=.00005)
    logs=[]
    for epoch in range(cfg['epochs']):
        order=ids.copy()
        random.Random(seed*100+epoch).shuffle(order)
        losses=[]
        for i in range(0,len(order),bs):
            ks=order[i:i+bs]
            b=torch.as_tensor(np.vstack([np.c_[np.full(len(targets[k]),j),targets[k]] for j,k in enumerate(ks)]),device=DEVICE,dtype=torch.float32)
            batch=dict(batch_idx=b[:,0],cls=b[:,1:2],bboxes=b[:,2:])
            optimizer.zero_grad(set_to_none=True)
            loss=lossfn(head(tensor(cache,ks)),batch)[0].sum()/len(ks)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params,5.)
            optimizer.step();scheduler.step()
            losses.append(loss.detach())
        logs.append(torch.stack(losses).mean().item())
        assert np.isfinite(logs[-1])
        print(tag,epoch+1,logs[-1],time.strftime('%H:%M:%S'),flush=True)
    # Write independent portable checkpoints, without optimizer or training data.
    dst=YOLO(LAYOUT)
    dst.model.load_state_dict(model.cpu().state_dict())
    dst.save(out/'detector.pt')
    put(out/'fit.json',dict(dataset=sha(out/'dataset.json'),parent=sha(parent),device=DEVICE,config=cfg,trainable=sum(p.numel() for p in params),losses=logs,weights=sha(out/'detector.pt'),steps=cfg['epochs']*((len(ids)+bs-1)//bs),code=sha(Path(__file__))),True)
if __name__=='__main__':
    tags=sys.argv[1:] or TAGS[1:]
    ids=list(dict.fromkeys(k for t in tags for k in read(PLAN)['sets'][t]))
    cache=extract(ids)
    for tag in tags:fit(tag,cache)
