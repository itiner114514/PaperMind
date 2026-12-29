"""Resident Paddle process. Read only trusted local filenames from the parent."""
import sys,json,traceback,paddle,cv2
from loop.common import paths
from papermind.ocr import Detector,Recognizer,rectify
det=Detector();rec=Recognizer();heads={}
for line in sys.stdin:
    try:
        tag,path=json.loads(line)
        if tag not in heads:heads[tag]=paddle.load(str(paths(tag)[1]))
        rec.fc.set_state_dict(heads[tag])
        image=cv2.imread(path)
        quads=det.predict(image)
        results=rec.predict([rectify(image,q) for q in quads])
        print('PM>'+json.dumps([dict(quad=q,text=t,score=s) for q,(t,s) in zip(quads,results)]),flush=True)
    except Exception:
        traceback.print_exc()
        print('PM>null',flush=True)
