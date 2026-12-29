// Same ONNX decoding as the original 1280 browser branch. It only receives pixels.
window.detectPage = (() => {
let session;
const size=1280;
const bytes=s=>{let str=atob(s),u=new Uint8Array(str.length);for(let i=0;i<str.length;i++)u[i]=str.charCodeAt(i);return u};
async function start(){
 if(session)return session;
 ort.env.wasm.numThreads=1;ort.env.wasm.proxy=false;ort.env.wasm.simd=true;
 const url=URL.createObjectURL(new Blob([bytes(window.pmWasm)],{type:'application/wasm'}));
 ort.env.wasm.wasmPaths={'ort-wasm-simd.wasm':url};
 try{session=await ort.InferenceSession.create(bytes(window.pmNet),{executionProviders:['wasm']})}finally{URL.revokeObjectURL(url)}
 return session;
}
function iou(a,b){
 const w=Math.max(0,Math.min(a[2],b[2])-Math.max(a[0],b[0])),h=Math.max(0,Math.min(a[3],b[3])-Math.max(a[1],b[1]));
 return w*h/((a[2]-a[0])*(a[3]-a[1])+(b[2]-b[0])*(b[3]-b[1])-w*h+1e-7)
}
return async function(im) {
  const model=await start(),w=im.naturalWidth,h=im.naturalHeight,ratio=size/Math.max(w,h),rw=Math.round(w*ratio),rh=Math.round(h*ratio),x0=Math.floor((size-rw)/2),y0=Math.floor((size-rh)/2);
  const tmp=document.createElement('canvas');tmp.width=tmp.height=size;
  const c=tmp.getContext('2d');c.fillStyle='#727272';c.fillRect(0,0,size,size);c.drawImage(im,x0,y0,rw,rh);
  const pix=c.getImageData(0,0,size,size).data,np=size*size,arr=new Float32Array(np*3);
  for(let i=0;i<np;i++){for(let k=0;k<3;k++)arr[k*np+i]=pix[4*i+k]/255}
  const result=await model.run({image:new ort.Tensor('float32',arr,[1,3,size,size])});
  const out=result.boxes.data,N=result.boxes.dims[2],rows=[];
  for(let i=0;i<N;i++){
   let k=0;for(let j=1;j<4;j++)if(out[i+(4+j)*N]>out[i+(4+k)*N])k=j;
   let s=out[i+(4+k)*N];if(k===3||s<.05)continue;
   const x=(out[i]-x0)/ratio,y=(out[i+N]-y0)/ratio,dx=out[i+2*N]/(ratio*2),dy=out[i+3*N]/(ratio*2);
   const b=[Math.max(0,x-dx),Math.max(0,y-dy),Math.min(w,x+dx),Math.min(h,y+dy)].map(Math.round);
   if(b[2]>b[0]&&b[3]>b[1])rows.push({c:k,score:s,bbox:b})
  }
  const detections=[];
  for(const b of rows.sort((a,b)=>b.score-a.score)){
   if(!detections.some(a=>a.c===b.c&&iou(a.bbox,b.bbox)>.65))detections.push(b);
   if(detections.length>=300)break;
  }
  return detections.map(d=>({bbox:d.bbox,confidence:d.score,kind:['question','instruction','response_slot'][d.c]}));
};
})();
