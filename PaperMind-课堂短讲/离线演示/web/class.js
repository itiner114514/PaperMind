'use strict';
// Snapshot local predictions only. The audit queue has no network client.
const titleMap={start:'第一版 V1',primary:'融合模型 advance',raw:'YOLO 回放',live:'YOLO 实时',free:'独立模型 V7'};
let db,volatile=false,queueMap=new Map();
function useQueue(){
 return new Promise(resolve=>{
  try{
   const request=indexedDB.open('papermind-class-v1',1);
   request.onupgradeneeded=()=>request.result.createObjectStore('tasks',{keyPath:'key'});
   request.onsuccess=()=>{
    db=request.result;
    const read=db.transaction('tasks').objectStore('tasks').getAll();
    read.onsuccess=()=>{for(const x of read.result)queueMap.set(x.key,x);refreshCount();resolve()};
    read.onerror=()=>{volatile=true;resolve()};
   };
   request.onerror=()=>{volatile=true;resolve()};
  }catch{volatile=true;resolve()}
 });
}
const ready=useQueue();
const jobs=()=>[...queueMap.values()].filter(x=>x.state==='pending').sort((a,b)=>b.count-a.count||b.time.localeCompare(a.time));
function refreshCount(){$('pending').textContent=jobs().length}
async function writeTask(x){
 queueMap.set(x.key,x);refreshCount();
 if(volatile)return;
 try{await new Promise((yes,no)=>{
 const tx=db.transaction('tasks','readwrite');tx.oncomplete=yes;tx.onabort=no;tx.onerror=no;
 tx.objectStore('tasks').put(x)
 })}catch{volatile=true}
}
async function digestBytes(bytes){
 const hash=await crypto.subtle.digest('SHA-256',bytes);
 return [...new Uint8Array(hash)].map(x=>x.toString(16).padStart(2,'0')).join('')
}
function readData(file){
 return new Promise((ok,fail)=>{const r=new FileReader();r.onload=()=>ok(r.result);r.onerror=fail;r.readAsDataURL(file)})
}
function identity(){return (rec.custom?'本机图片':(split==='test'?'测试卷 ':'训练卷 ')+rec.id)+' / '+titleMap[mode]}
async function submit(kind,comment){
 const r=rec,t=mode,cut=t==='live'?Number($('cutoff').value)/100:t==='start'?[.25,.25,.25]:t==='free'?null:[.3,.425,.6];
 const snapshot={model:titleMap[t],mode:t,slide:r.id,title:r.title,split:r.custom?'local':r.split,
 usage:r.split==='test'?'audit_only':'review_only',width:im.naturalWidth,height:im.naturalHeight,format:'xyxy-pixel',cut,
 boxes:t==='live'?live.filter(b=>b.confidence>=cut):r[t].boxes};
 const image=r.custom?await readData(r.file):im.src;
 const sha=r.sha||await digestBytes(await r.file.arrayBuffer());
 await ready;
 const key=await digestBytes(new TextEncoder().encode(JSON.stringify([sha,snapshot,kind])));
 const last=queueMap.get(key), count=(last?.count||0)+1;
 const task={key,sha,kind,comment:comment||last?.comment||'',time:new Date().toISOString(),count,state:kind==='正确'?'correct':'pending',snapshot,image};
 await writeTask(task);
 $('notice').textContent=(kind==='正确'?'已记为正确':count>1?'已合并同类上报，共 '+count+' 次':'已生成复核任务')+(volatile?'，仅本次有效，请导出':'，已保存到本机');
}
function failure(){$('notice').textContent='无法保存，请使用新版 Chrome 或 Edge 打开完整目录。'}
$('correct').onclick=async()=>{try{await submit('正确','')}catch{failure()}};
$('flag').onclick=()=>{$('who').textContent=identity();$('reportForm').reset();$('report').showModal()};
$('reportForm').onsubmit=async e=>{
 e.preventDefault();$('submitTask').disabled=true;
 try{await (linked?sendIssue:submit)($('typ').value,$('fix').value.trim())}catch(e){if(linked)$('notice').textContent=e.message;else failure()}
 finally{$('submitTask').disabled=false;$('report').close()}
};
function showQueue(){
 const rows=jobs();
 $('queueInfo').textContent='待复核 '+rows.length+' 条，已复核 '+[...queueMap.values()].filter(x=>x.state==='done').length+' 条。'+(volatile?'仅保留到关闭页面，请导出。':'数据只保存在当前浏览器。');
 $('entries').replaceChildren();$('archive').disabled=!rows.length;
 for(const x of rows){
  const n=document.createElement('div');n.className='row';
  n.innerHTML='<img alt=""><div><b></b><small></small><span></span></div><button>修正标注</button>';
  n.querySelector('img').src=x.image;
  n.querySelector('b').textContent=(x.snapshot.slide==='local'?x.snapshot.title:'试卷 '+x.snapshot.slide)+'　'+x.kind+' × '+x.count;
  n.querySelector('small').textContent=x.snapshot.model+' / '+x.snapshot.boxes.length+' 个预测框 / '+(x.snapshot.split==='test'?'测试页只读审计':'待人工确认');
  n.querySelector('span').textContent=x.comment;
  n.querySelector('button').onclick=async()=>{
    const q={issue:x.kind,comment:x.comment};
    if(x.snapshot.slide==='local')openReview({...q,file:1},await (await fetch(x.image)).blob(),x);
    else if(x.snapshot.mode==='live')openReview({...q,live:1},{key:x.snapshot.slide,mode:'live',boxes:x.snapshot.boxes},x);
    else openReview({...q,gallery:x.snapshot.slide,mode:x.snapshot.mode},null,x)
  };
  $('entries').append(n);
 }
}
$('queue').onclick=async()=>{await ready;showQueue();$('jobs').showModal()};
$('archive').onclick=()=>{
 const link=document.createElement('a');link.href=URL.createObjectURL(new Blob([JSON.stringify({schema:'papermind.classroom.review.v1',tasks:jobs()})],{type:'application/json'}));
 link.download='PaperMind-review.json';link.click();setTimeout(()=>URL.revokeObjectURL(link.href),3000);
};
for(const b of document.querySelectorAll('[data-close]'))b.onclick=()=>b.closest('dialog').close();
document.addEventListener('keydown',e=>{
 if(busy||loading||rec.custom||document.querySelector('dialog[open]')||e.ctrlKey||e.altKey||e.metaKey||['INPUT','SELECT','TEXTAREA'].includes(e.target.tagName))return;
 if(/^[1234]$/.test(e.key))$('views').children[Number(e.key)-1].click()
});
// Recompute from per-page confidence/hit logs, before display cutoffs.
function scoreRows(rows){
 const totals=[],scores=[];
 for(let c=0;c<3;c++){
  const n=rows.reduce((s,r)=>s+r.n[c],0);
  const pairs=rows.flatMap(r=>r.ap[c]).sort((a,b)=>b[0]-a[0]);
  let count=0;const precision=[],recall=[];
  for(const [,hit] of pairs){count+=hit;precision.push(count/(precision.length+1));recall.push(count/n)}
  for(let i=precision.length-2;i>=0;i--)precision[i]=Math.max(precision[i+1],precision[i]);
  let j=0,sum=0;
  for(let k=0;k<=100;k++){while(j<recall.length&&recall[j]<k*.01)j++;sum+=precision[j]||0}
  scores.push(sum/101);totals.push(n)
 }
 scores.push(scores.reduce((a,b)=>a+b)/3);totals.push(totals.reduce((a,b)=>a+b));
 return {totals,scores}
}
function recalc(){
 const v=scoreRows(firstModel),y=scoreRows(pmEvidence.raw),p=scoreRows(pmEvidence.primary),fmt=v=>(100*v).toFixed(2)+'%';
 const m=layoutCounts.reduce((s,v)=>[s[0]+v[3],s[1]+v[4]],[0,0]);
 $('mergeNote').textContent='只看后两列，题目阈值同取 0.30。单独使用 YOLO 的并题误检有 '+m[0]+' 个，融合后有 '+m[1]+' 个。这个阈值只用于数错框。';
 $('metrics').replaceChildren();
 [...names,'mAP50'].forEach((name,i)=>{
 const row=$('metrics').insertRow();
 for(const t of [name,p.totals[i],fmt(v.scores[i]),fmt(y.scores[i]),fmt(p.scores[i])])row.insertCell().textContent=t
 });
 $('basis').textContent='从第一版到最终版提高 '+((p.scores[3]-v.scores[3])*100).toFixed(2)+' 个百分点。后两列共用一个 1280 检测器，加入融合后提高 '+((p.scores[3]-y.scores[3])*100).toFixed(2)+' 个百分点。';
}
$('eval').onclick=()=>{recalc();$('results').showModal()};
$('redo').onclick=()=>{recalc();$('redo').textContent='已重新计算';setTimeout(()=>$('redo').textContent='重新计算',1200)};

const slideTitles=["PaperMind 实拍数学试卷的题目切分与反馈闭环","实拍试卷的版面难点","第一版由 YOLO 画框，OCR 读字","第一版读出了 78 × 101，却漏掉了题目框","题目检测的历次改进与测试结果","最终版：文字行独立生成题目框后合并","同一张试卷上，融合模型把两道题分开了","从第一版到最终版，mAP50 提高 8.98 个百分点","从一次纠错到下一轮训练","上报漏检后，标注员可以直接修改预测框","轻量模型三轮复训后，反馈组 mAP50 达到 42.97%","两组的检测差距约有 88% 来自答题区","标注量相同时，两组检测成绩接近","从一条标注追溯到模型版本","同一份反馈用于复训，只有一版通过发布校验","三折训练让模型见到更多错框","新增 882 页试卷，迁移收益有限","反馈处理与模型发布流程"];
// Offline slide show. Keep model state and the current presentation position in one tab.
let slideNumber=1;
slideTitles.forEach((t,i)=>$('jump').append(new Option((i<11?'':'答疑 ')+(i+1)+'　'+t,String(i+1))));
$('jump').onchange=()=>{if($('jump').value)go(+$('jump').value);$('jump').value='';$('toDemo').focus()};

function go(n){
 slideNumber=Math.min(slideTitles.length,Math.max(n,1));
 $('projectCode').hidden=slideNumber!==1;
 $('projection').src='web/slides/s-'+slideNumber+'.png';
 $('projection').alt=slideTitles[slideNumber-1];$('folio').textContent=slideNumber<=11?slideNumber+' / 11':('答疑 '+slideNumber+' / '+slideTitles.length);
 $('backSlide').disabled=slideNumber===1;
 $('forwardSlide').disabled=slideNumber===slideTitles.length;$('forwardSlide').textContent=slideNumber===11?'进入答疑':'下一页';
 $('toDemo').textContent=({2:'看 94 个区域',4:'看第一版漏检',7:'对比试卷 402',8:'复算三组结果',9:'演示标注闭环',10:'演示标注闭环',11:'重放七版评估',14:'重放七版评估'})[slideNumber]||'试卷库';
 $('toDemo').classList.toggle('green',[2,4,7,8,9,10,11,14].includes(slideNumber));
}
function project(){
 if($('deck').open)return;
 $('deck').showModal();go(slideNumber);$('toDemo').focus({preventScroll:true})
}
function hideShow(){
 $('deck').close();
 $('play').textContent='继续放映';
}
async function demo(){
 if(slideNumber===2){showDense();return}
 if(slideNumber===8){$('eval').click();return}
 if(slideNumber===9||slideNumber===10){openReview({sample:'051',wide:1});return}
 if(slideNumber===11||slideNumber===14){openReplay();return}
 const example=slideNumber===4?'start':slideNumber===7?'raw':null;
 if(example)slideNumber+=1;
 hideShow();
 if(example&&!busy){
  view='model';checks.forEach(c=>c.checked=true);$('labels').checked=false;
  mode=example;
  await choose('test',pages.test.findIndex(r=>r.id==='402'));
  if(rec.id!=='402')return;
  mode=example;view='model';info();
  if(im&&!loading){focusOn=true;setZoom(false);$('focus').textContent='返回整页';render()}
  $('method').focus({preventScroll:true});$('method').blur()
 }
}
$('play').onclick=project;
$('deck').oncancel=e=>{e.preventDefault();hideShow()};
$('toDemo').onclick=demo;
$('expand').onclick=async()=>{
 try{if(document.fullscreenElement)await document.exitFullscreen();else await document.documentElement.requestFullscreen()}
 catch{$('expand').textContent='请用浏览器全屏'}
};
document.addEventListener('fullscreenchange',()=>{$('expand').textContent=document.fullscreenElement?'退出全屏':'全屏'});
$('startover').onclick=()=>go(1);$('projection').onclick=$('forwardSlide').onclick=()=>go(slideNumber+1);$('backSlide').onclick=()=>go(slideNumber-1);
document.addEventListener('keydown',e=>{
 if(e.target.id==='jump'||e.metaKey||e.ctrlKey||e.altKey||document.querySelector('dialog[open]:not(#deck)'))return;
 const key=e.key;
 if(!$('deck').open){
  if(key.toLowerCase()==='p'&&!document.querySelector('dialog[open]')&&!['INPUT','TEXTAREA','SELECT'].includes(e.target.tagName))project();
  return
 }
 if(['ArrowRight','PageDown',' '].includes(key)){go(slideNumber+1)}
 else if(['ArrowLeft','PageUp'].includes(key))go(slideNumber-1);
 else if(/^[1-9]$/.test(key))go(Number(key));
 else if(key==='0')go(10);
 else if(key==='Home')go(1);
 else if(key==='End')go(slideTitles.length);
 else if(key.toLowerCase()==='d')demo();
 else if(key.toLowerCase()==='r')openReplay();
 else if(key.toLowerCase()==='p')hideShow();
 else return;
 e.preventDefault();e.stopImmediatePropagation();
},true);


const layButtons=Array.from(document.querySelectorAll('#labelFilters button'));
function showLayer(which) {
 const selected=layButtons.map((b,j)=>{b.style.setProperty('--tint',colors[j]);b.setAttribute('aria-pressed',which==='all'||which===j?'true':'false');return which==='all'||which===j});
 const boxes=$('visibleLabels');boxes.replaceChildren();
 for(const [k,x,y,x2,y2] of truth922){
  if(!selected[k])continue;
  const e=document.createElement('div');
  Object.assign(e.style,{left:x/10+'%',top:y/10+'%',width:(x2-x)/10+'%',height:(y2-y)/10+'%',borderColor:colors[k],backgroundColor:colors[k]+'0f'});boxes.append(e);
 }
}
function showDense(){
 showLayer('all');
 $('exhibit').classList.remove('big');$('enlarge').textContent='放大试卷';
 const packed=layoutCounts.filter(([a,b,c])=>a+b+c>=30).length;
 $('pageTotals').textContent='这是标注最密的一页。全部 120 页测试卷中，有 '+packed+' 页至少包含 30 个区域。';
 $('crowded').showModal();$('exhibit').scrollTop=0;
}
layButtons.forEach((b,i)=>b.onclick=()=>showLayer(i));
$('allBoxes').onclick=()=>showLayer('all');$('noBoxes').onclick=()=>showLayer('none');
$('enlarge').onclick=()=>{$('enlarge').textContent=$('exhibit').classList.toggle('big')?'整页显示':'放大试卷'};
function rerun(){
 const tbody=$('numbers');tbody.replaceChildren();
 const vals={};
 for(const [tag,rows] of Object.entries(paperHistory)){
  const {scores}=scoreRows(rows);vals[tag]=scores[3];
  const row=tbody.insertRow();
  for(const cell of [tag,String(30+40*Number(tag[1])),...scores.map(n=>(100*n).toFixed(2)+'%')])row.insertCell().textContent=cell;
 }
 $('advantage').textContent='第三轮，反馈组领先 '+((vals.F3-vals.R3)*100).toFixed(2)+' 个百分点。两组均使用 150 页训练卷，反馈组多了 524 个标注框。';
}
function openReplay(){rerun();$('reproduce').showModal()}
$('again').onclick=()=>{rerun();$('again').textContent='已复算 7 个版本';setTimeout(()=>$('again').textContent='重新计算',1400)};
if(location.hash==='#show')project();
if(/^#p[0-9]+$/.test(location.hash)){go(Number(location.hash.slice(2)));project()}
