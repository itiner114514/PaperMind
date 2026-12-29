"""Static INT8 convolution calibration on seed pages only. Compare identical preprocessing on CPU."""
from loop.engine import *
from loop.score import page,summarise
import onnx,onnxruntime as ort
from onnxruntime.quantization import quantize_static,QuantType,QuantFormat,CalibrationDataReader
from ultralytics.nn.modules import Detect
tag=read(O/'frozen.json')['gate']['chosen']
dest=O/'quant';dest.mkdir(exist_ok=True)
fp=dest/'detector.onnx'
q8=dest/'int8.onnx'
def get(k):
    return prepare(cv2.imread(str(SRC/f'{k}.jpg'),cv2.IMREAD_COLOR|cv2.IMREAD_IGNORE_ORIENTATION))
class Calibrate(CalibrationDataReader):
    def __init__(self):self.it=iter(keys('cold')[:20])
    def get_next(self):
        k=next(self.it,None)
        if k is None:return None
        return {'image':get(k)[0]}
def export():
    net=YOLO(paths(tag)[0]).model.float().eval().fuse(verbose=False)
    for m in net.modules():
        if isinstance(m,Detect):m.export=True;m.format='onnx';m.dynamic=False;m.xyxy=False
    with torch.no_grad():
        x=torch.zeros(1,3,960,960)
        net(x)
        torch.onnx.export(net,x,str(fp),opset_version=17,dynamo=False,input_names=['image'],output_names=['detections'])
    onnx.checker.check_model(str(fp))
    quantize_static(str(fp),str(q8),Calibrate(),quant_format=QuantFormat.QDQ,op_types_to_quantize=['Conv'],activation_type=QuantType.QUInt8,weight_type=QuantType.QInt8,per_channel=True)
    onnx.checker.check_model(str(q8))
def benchmark():
    opt=ort.SessionOptions();opt.intra_op_num_threads=4;opt.inter_op_num_threads=1
    sess=[ort.InferenceSession(str(p),opt,providers=['CPUExecutionProvider']) for p in (fp,q8)]
    def run(i,x,m):
        start=time.perf_counter()
        b=post(torch.from_numpy(sess[i].run(None,{'image':x})[0]),m,.001)
        return b,1000*(time.perf_counter()-start)
    for k in keys('val')[:3]:
        for i in [0,1]:run(i,*get(k))
    sample=[[],[]];times=[[],[]]
    for j,k in enumerate(keys('test')):
        x,m=get(k);w,h=m[:2]
        for i in [j%2,1-j%2]:
            b,ms=run(i,x,m);b[:,:4]*=np.array([1000/w,1000/h]*2)
            sample[i].append(page(k,b));times[i].append(ms)
        if j%20==0:print(j,flush=True)
    result=dict(model=tag,calibration=keys('cold')[:20],pages=120)
    for i,p in enumerate([fp,q8]):
        v=dict(summarise(sample[i]),sha=sha(p),bytes=p.stat().st_size,p50=np.median(times[i]),p95=np.percentile(times[i],95))
        result[p.name]=v
        put(dest/(p.stem+'-trace.json'),dict(pages=sample[i],latency=times[i]))
    put(dest/'report.json',result);print(result)
if __name__=='__main__':
    if not q8.exists():export()
    benchmark()
