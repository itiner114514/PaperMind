"""Frozen seed teacher. No held-out pages or labels are used for this prediction pass."""
from scripts.math_split import ROOT, RUN, SRC, keys, read, sha
from papermind.pipeline import LAYOUT
import cv2, json, shutil
from ultralytics import YOLO
if __name__=='__main__':
    path=ROOT/'artifacts/loop/boxes'
    path.mkdir(parents=True,exist_ok=True)
    model=YOLO(LAYOUT)
    h=sha(LAYOUT)
    for j,k in enumerate(keys('full')):
        p=path/f'{k}.json'
        prev=RUN/'cold/boxes1280'/p.name
        if prev.exists() and read(prev)['hash']==h:
            shutil.copyfile(prev,p)
            continue
        if p.exists() and read(p)['hash']==h:continue
        im=cv2.imread(str(SRC/f'{k}.jpg'),cv2.IMREAD_COLOR|cv2.IMREAD_IGNORE_ORIENTATION)
        y=model.predict(im,imgsz=1280,device='mps',rect=False,conf=.001,iou=.65,verbose=False)[0].boxes.cpu()
        p.write_text(json.dumps(dict(boxes=y.data.tolist(),hash=h,width=im.shape[1],height=im.shape[0])))
        if j%25==0: print(j,k,flush=True)
