'use strict';
const $=id=>document.getElementById(id), canvas=$('page'), ctx=canvas.getContext('2d');
const kinds=['question','instruction','response_slot'], names=['题目','说明','答题区'], colors=['#0561d4','#8532bd','#c95208'];
const checks=[...document.querySelectorAll('.show')], pages=window.paperPages;
let focusOn=false,liveMS=0,rec,im,active=[],view='model',mode='primary',split='test',index=0,revision=0,live=null,loading=false,busy=false,engine;
function status(s,err=false){$('status').textContent=s;$('status').classList.toggle('error',err)}
function pressed(parent,key){for(const b of $(parent).children)b.setAttribute('aria-pressed',String(b.dataset.id===key))}
function info(){
 const custom=rec?.custom;
 $('editPage').textContent=custom?'工作台重新识别并修正':'修正标注';$('beginView').hidden=$('v1mode').hidden=!rec?.start;if(mode==='start'&&!rec?.start)mode='primary';
 $('badge').textContent=mode==='live'?'浏览器计算':'预计算结果';
 $('method').value=mode;
 for(const m of $('method').options)m.disabled=custom&&m.value!=='live';
 $('livePanel').hidden=mode!=='live';
 $('note').textContent={
   start:'第一版 V1，896 输入。OCR 记录为「78×101」，但检测器没有画出独立题框。',primary:'YOLO 与 OCR 文字行共同提框，结合上下文核验边界。使用最新的说明重排模型。',
   raw:'1280 单尺度视觉检测。与融合回放采用相同的分类显示阈值。',
   free:'V7 独立分支通过图像网格和 OCR 文字行生成候选，不调用 YOLO。',
   live:'在本机运行 1280 单尺度 YOLO。只用图像，不运行 OCR 或后续融合。'
 }[mode];
 $('tip').textContent=custom?'本机导入的图片只做实时检测。切换左侧试卷可回到完整版结果。':'按 1 至 4 切换视图，左右方向键换页。';
 $('ocr').disabled=(mode==='live'||mode==='raw')||!rec||!rec[mode]?.text.length;
 $('lines').textContent=$('ocr').disabled?'未启用':rec[mode].text.length+' 行 ↗';
 for(const b of $('views').children)b.disabled=custom&&b.dataset.id!=='plain'&&b.dataset.id!=='raw';$('views').children[1].textContent=custom?'实时结果':'YOLO';
 pressed('views',view==='model'?(mode==='live'&&rec.custom?'raw':mode):view);
 $('editPage').disabled=$('flag').disabled=$('correct').disabled=busy||!im||loading||(mode==="live"&&!live)||view!=='model';
 $('notice').textContent='';
 $('prev').disabled=$('next').disabled=!!custom;
 $('run').disabled=busy||loading||!im;
}
function loadScript(src){
 return new Promise((resolve,reject)=>{
  const node=document.createElement('script');node.src=src;node.onload=()=>{node.remove();resolve()};node.onerror=()=>{node.remove();reject(Error('资源加载失败'))};document.head.append(node);
 });
}
function tab(s){
 split=s;pressed('split',split);
 $('pages').replaceChildren(...pages[split].map((r,i)=>{
   const button=document.createElement('button');button.className='item';button.dataset.id=r.id;
   button.innerHTML='<img loading="lazy" alt="" src="'+"web/thumbs/"+r.id+".jpg"+'"><span>'+r.title+'<small>'+(s==='train'?'训练':'测试')+' / '+r.id+'</small></span>';
   button.onclick=()=>choose(s,i);return button;
 }));
}
function setZoom(on){$('surface').classList.toggle('zoomed',on);$('zoom').textContent=on?'适应窗口':'放大查看';$('surface').scrollTo(0,0)}
function toggleZoom(){if(focusOn){toggleFocus();return}setZoom(!$('surface').classList.contains('zoomed'))}
function mark(){
 pressed('pages',rec.id);
 const current=$('pages').querySelector('[aria-pressed=true]');
 if(current){
  const box=$('pages'),r=current.getBoundingClientRect(),b=box.getBoundingClientRect();
  if(r.bottom>b.bottom||r.top<b.top)box.scrollTop+=r.top-b.top;
  if(r.right>b.right||r.left<b.left)box.scrollLeft+=r.left-b.left;
 }
}
async function choose(s,i){
 if(busy)return;
 if(s!==split||!$('pages').children.length)tab(s);
 if(rec?.custom){mode='primary';view='model'}
 index=(i+pages[s].length)%pages[s].length;
 await load(pages[s][index]);
}
async function load(r,file){
 const id=++revision;
 loading=true;live=null;im=null;active=[];rec=r;focusOn=false;$('focus').hidden=!['333','402'].includes(r.id);$('focus').textContent=focusName();setZoom(false);mark();info();
 $('pname').textContent=r.custom?r.title:(split==='test'?'测试':'训练')+' / '+r.id+'　'+r.title;
 $('dims').textContent='';$('editPage').disabled=$('flag').disabled=$('correct').disabled=true;$('notice').textContent='';status('读取图片中…');canvas.width=1;canvas.height=1;
 $('json').disabled=$('save').disabled=true;
 try{
  const image=new Image();
  if(file){image.src=URL.createObjectURL(file);r.file=file;}
  else{
   // Local JPEGs drawn directly from file:// may block pixel reads. Use byte-identical data URLs.
   if(!window.pmImages[r.id])await loadScript('web/images/'+r.id+'.js');
   const url=window.pmImages[r.id];delete window.pmImages[r.id];
   if(id!==revision)return;
   image.src=url;
  }
  try{await image.decode()}finally{if(file)URL.revokeObjectURL(image.src)}
  if(id!==revision)return;
  if(image.naturalWidth*image.naturalHeight>36000000||Math.max(image.naturalWidth,image.naturalHeight)>13000)throw Error('图片过大，请缩小后导入');
  im=image;canvas.width=image.naturalWidth;canvas.height=image.naturalHeight;
  $('dims').textContent=canvas.width+' × '+canvas.height+(file?' · 本机图片':' · '+(index+1)+' / '+pages[split].length);
  loading=false;info();render();
  if(mode==='live'&&view==='model')await run();
 }catch(e){if(id===revision){loading=false;status(file?'读取失败，请选择有效的 JPG、PNG 或 WebP 图片。':'图片读取失败。请完整解压，并保留 web 和 samples 目录。',true)}}
}
function matching(pred,truth){
 const rest=truth.slice();let hits=0;
 for(const p of [...pred].sort((a,b)=>b.confidence-a.confidence)){
  let best=-1,value=0;const [a,b,c,d]=p.bbox;
  rest.forEach((g,j)=>{
   if(p.kind!==g.kind)return;
   const [x,y,r,t]=g.bbox,A=Math.max(0,Math.min(r,c)-Math.max(a,x))*Math.max(0,Math.min(t,d)-Math.max(b,y));
   const v=A/((r-x)*(t-y)+(c-a)*(d-b)-A);
   if(v>value){best=j;value=v}
  });
  if(value>=.5){hits++;rest.splice(best,1)}
 }
 return [hits,pred.length-hits,rest.length];
}
function focusName(){return rec.id==='402'?'放大计算题':'放大几何题'}
function render(){
 if(!im||loading)return;
 const pred=mode==='live'?(live?.filter(b=>b.confidence>=Number($('cutoff').value)/100)??null):rec[mode].boxes;
 const gt=rec.truth;
 $('percent').textContent=$('cutoff').value+'%';pressed('views',view==='model'?(mode==='live'&&rec.custom?'raw':mode):view);
 $('editPage').disabled=$('flag').disabled=$('correct').disabled=busy||!im||loading||(mode==="live"&&!live)||view!=='model';
 $('notice').textContent='';
 if(canvas.width!==im.naturalWidth||canvas.height!==im.naturalHeight){canvas.width=im.naturalWidth;canvas.height=im.naturalHeight}
 ctx.drawImage(im,0,0);
 kinds.forEach((kind,i)=>{
  $('n'+i).textContent=pred?pred.filter(b=>b.kind===kind).length:'—';
  $('g'+i).textContent=gt?gt.filter(b=>b.kind===kind).length:'—';
 });
 if(gt&&pred){
  const [h,f,m]=matching(pred,gt);
  $('stats').innerHTML='命中 <b>'+h+'</b>　误检 <b>'+f+'</b>　漏检 <b>'+m+'</b><br><small>全页统计，同类匹配 IoU ≥ 0.5</small>';
 }else $('stats').textContent='';
 const boxes=view==='plain'?[]:view==='truth'?gt:pred;
 active=(boxes||[]).filter(d=>checks[kinds.indexOf(d.kind)].checked);
 const lw=Math.max(2,Math.round(canvas.width/375)),fs=Math.max(14,Math.round(canvas.width/66));
 ctx.font='bold '+fs+'px sans-serif';ctx.lineWidth=lw;
 for(const d of [...active].reverse()){
  const [x,y,x2,y2]=d.bbox,k=kinds.indexOf(d.kind);
  ctx.strokeStyle=ctx.fillStyle=colors[k];ctx.strokeRect(x,y,x2-x,y2-y);
  ctx.globalAlpha=.05;ctx.fillRect(x,y,x2-x,y2-y);ctx.globalAlpha=1;
  if(!$('labels').checked)continue;
  const str=names[k]+(view==='truth'?'':' '+Math.round(d.confidence*100)+'%');
  const width=ctx.measureText(str).width+14,tx=Math.min(x,canvas.width-width),ty=Math.max(0,y-fs-10);
  ctx.fillRect(tx,ty,width,fs+10);ctx.fillStyle='white';ctx.fillText(str,tx+7,ty+fs+1);
 }
 if(focusOn){
 const cropped=rec.id==='402'?ctx.getImageData(0,80,2736,1550):ctx.getImageData(0,160,3000,1700);
 canvas.width=cropped.width;canvas.height=cropped.height;ctx.putImageData(cropped,0,0);
 }
 $('save').disabled=false;$('json').disabled=view==='plain'||!boxes;
 if(!busy)status(view==='plain'?'原图，统计保留上次预测':view==='truth'?'原始标注，统计保留上次预测':mode==='live'?(live?'本机推理完成，用时 '+(liveMS/1000).toFixed(2)+' 秒':'等待实时检测'):mode==='start'?'V1 检测阈值 0.25':mode==='free'?'V7 独立分支':'显示阈值为 0.30 / 0.425 / 0.60');
}
async function run(){
 if(!im||busy||loading)return;
 const t0=performance.now();busy=true;view='model';info();render();
 for(const b of document.querySelectorAll('.item,#split button,#views button,#prev,#next,#pick,#method,#save,#json,#cutoff,.show,#labels'))b.disabled=true;
 status('正在本机检测，请稍候…');
 let err;
 try{
  if(!engine)engine=loadScript('web/ort.js').then(()=>loadScript('web/weights.js')).then(()=>loadScript('web/infer.js'));
  await engine;live=await window.detectPage(im);liveMS=performance.now()-t0;
 }catch(e){engine=null;err=e;console.error(e)}
 finally{
  busy=false;
  for(const b of document.querySelectorAll('.item,#split button,#views button,#prev,#next,#pick,#method,#cutoff,.show,#labels'))b.disabled=false;
  info();render();if(err)status('运行失败。请用新版 Chrome 或 Edge 完整解压后重试。',true);
 }
}
function toggleFocus(){
 if(loading||!im||!['333','402'].includes(rec.id)||busy)return;
 focusOn=!focusOn;setZoom(false);$('focus').textContent=focusOn?'返回整页':focusName();
 render();
}
$('focus').onclick=toggleFocus;
function download(blob,suffix){
 if(!blob)return;
 const a=document.createElement('a');a.href=URL.createObjectURL(blob);
 a.download=(rec.custom?'local':split+'-'+rec.id)+'-'+(view==='model'?mode:view)+suffix;a.click();
 setTimeout(()=>URL.revokeObjectURL(a.href),3000);
}
function local(f){
 if(!f||busy||document.querySelector('dialog[open]'))return;
 if(!/image\/(png|jpeg|webp)/.test(f.type))return status('请选择 JPG、PNG 或 WebP 图片。',true);
 mode='live';view='model';load({custom:true,title:f.name,id:'local'},f);
}
for(const b of $('split').children)b.onclick=()=>choose(b.dataset.id,0);
for(const b of $('views').children)b.onclick=()=>{
 const v=b.dataset.id;
 if(v==='raw'||v==='primary'||v==='start'){mode=rec.custom?'live':v;view='model'}
 else view=v;
 info();render();if(view==='model'&&mode==='live'&&!live)run()
};
$('method').onchange=()=>{mode=$('method').value;view='model';info();render();if(mode==='live'&&!live)run()};
$('prev').onclick=()=>choose(split,index-1);$('next').onclick=()=>choose(split,index+1);
$('pick').onclick=()=>$('file').click();$('file').onchange=e=>{local(e.target.files[0]);e.target.value=''};
$('cutoff').oninput=render;$('run').onclick=run;checks.forEach(c=>c.onchange=render);$('labels').onchange=render;
$('ocr').onclick=()=>{$('text').textContent=rec[mode].text.join('\n');$('reader').showModal();$('reader').scrollTop=0};
$('close').onclick=()=>$('reader').close();
$('zoom').onclick=canvas.onclick=toggleZoom;
$('save').onclick=()=>canvas.toBlob(b=>download(b,'.png'));
$('json').onclick=()=>download(new Blob([JSON.stringify({page:rec.id,file:rec.custom?rec.title:rec.src,split:rec.custom?null:split,source:view==='truth'?'annotation':mode,format:'xyxy-pixel',width:im.naturalWidth,height:im.naturalHeight,threshold:mode==='live'&&view==='model'?Number($('cutoff').value)/100:mode!=='free'&&view==='model'?[.3,.425,.6]:null,boxes:active},null,2)],{type:'application/json'}),'.json');
window.ondragover=e=>{e.preventDefault();$('drop').classList.add('drag')};
window.ondragleave=()=>$('drop').classList.remove('drag');
window.ondrop=e=>{e.preventDefault();$('drop').classList.remove('drag');local(e.dataTransfer.files[0])};
document.addEventListener('keydown',e=>{
 if(!busy&&!rec.custom&&!document.querySelector('dialog[open]')&&!['INPUT','SELECT'].includes(e.target.tagName)&&['ArrowLeft','ArrowRight'].includes(e.key)){
  e.preventDefault();choose(split,index+(e.key==='ArrowRight'?1:-1));
 }
});
window.pmImages={};choose('test',0);
