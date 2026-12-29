'use strict';
const linked=location.protocol==='http:'&&location.pathname==='/demo';
const service=linked?location.origin:'http://127.0.0.1:18084';
let attachment,priorTask,deadline;
const frame=$('reviewFrame');
function closeReview(){
 clearTimeout(deadline);$('reviewDialog').close();frame.src='about:blank';attachment=priorTask=null;
 if(linked)syncCount();
}
$('reviewDialog').oncancel=e=>{e.preventDefault();frame.contentWindow.postMessage({pm:'leave'},service)};
function openReview(q={},file=null,task=null){
 attachment=file;priorTask=task;
 $('missing').hidden=true;frame.hidden=false;
 frame.src=service+'/?'+new URLSearchParams(q);
 $('reviewDialog').showModal();
 deadline=setTimeout(()=>{frame.hidden=true;$('missing').hidden=false},12000);
}
addEventListener('message',async e=>{
 if(e.source!==frame.contentWindow||e.origin!==service)return;
 const m=e.data?.pm;clearTimeout(deadline);
 if(m==='ready'){frame.hidden=false;$('missing').hidden=true}
 if(m==='history'){closeReview();openReplay()}
 if(m==='live'&&attachment)frame.contentWindow.postMessage({pred:attachment},service);
 if(m==='file'&&attachment)frame.contentWindow.postMessage({file:attachment},service);
 if(m==='close')closeReview();
 if(m==='reported'||m==='submitted'){
   $('notice').textContent=e.data.task?'任务 #'+e.data.task+(m==='reported'?' 已上报':' 已提交修正'):'已保存审计记录';
   if(priorTask&&(m==='submitted'||e.data.status==='audit')){
     await writeTask({...priorTask,state:'done',task:e.data.task});showQueue()
   }
 }
});
function liveSnapshot(){
 return {key:rec.id,mode:'live',boxes:live.filter(b=>b.confidence>=Number($('cutoff').value)/100)}
}
function galleryReview(){
 if(!im||!rec||loading||busy)return;
 if(rec.custom)return openReview({file:1},rec.file);
 if(mode==='live')return openReview({live:1},liveSnapshot());
 openReview({gallery:rec.id,mode})
}
async function syncCount(){
 try{const st=await (await fetch('/status')).json();$('pending').textContent=st.pending}
 catch{$('pending').textContent='—'}
}
async function sendIssue(kind,comment){
 const post=async(url,body)=>{
  const opts={method:'POST',headers:{'X-PaperMind':'review'},body};
  if(!(body instanceof FormData)){opts.headers['Content-Type']='application/json';opts.body=JSON.stringify(body)}
  const r=await fetch('/'+url,opts);if(!r.ok)throw Error('工作台连接失败，请重试');return r.json()
 };
 let p;
 if(rec.custom){const f=new FormData();f.append('file',rec.file);p=await post('recognize',f)}
 else p=await post('gallery',mode==='live'?liveSnapshot():{key:rec.id,mode});
 const e=await post('report',{uid:p.uid,kind,comment});
 $('notice').textContent=e.task?'已创建复核任务 #'+e.task:e.status==='audit'?'已保存审计记录，不进入训练。':'已标记正确';
 syncCount();if(e.task)openReview({task:e.task})
}
$('integrated').onclick=()=>openReview({sample:'051'});
$('editPage').onclick=galleryReview;
$('retryReview').onclick=closeReview;
if(linked){
 $('submitTask').textContent='上报并打开复核任务';
 $('queue').onclick=()=>openReview({queue:1});
 $('correct').onclick=async()=>{try{await sendIssue('正确','')}catch(e){$('notice').textContent=e.message}};
 syncCount();
}
const initial=new URLSearchParams(location.search);
if(initial.has('review'))openReview({sample:'051',...(initial.has('wide')?{wide:1}:{})});
