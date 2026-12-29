'use strict';
const $=id=>document.getElementById(id), params=new URLSearchParams(location.search);
const names=['题目','说明','答题区','文字行'], colors=['#0865e1','#a242c2','#db6500','#018560'];
const layers=[true,true,true,false], svg=$('overlay');
let data, boxes=[], selected=-1, historyStack=[], drag, drawing=false, zoom=1;
let eventRow, submitted=false, revision, busy=false, timer, state, training=false;
const changed=()=>data && JSON.stringify(data.boxes)!==JSON.stringify(boxes);
const editable=()=>data&&!submitted&&['full','upload'].includes(data.split);
const saved=()=>!changed()||submitted;
const warn=()=>saved()||confirm('当前修正还未提交，确定放弃修改？');
const say=(msg='',err=false)=>{$('note').textContent=msg;$('note').className=err?'error':''};
async function request(path,body){
 const opt=body?{method:'POST',headers:{'X-PaperMind':'review'},body}:{}; 
 if(body && !(body instanceof FormData)){opt.headers['Content-Type']='application/json';opt.body=JSON.stringify(body)}
 const r=await fetch('/'+path,opt);
 if(!r.ok){const d=await r.json().catch(()=>({}));throw Error(typeof d.detail==='string'?d.detail:'操作失败，请检查本机服务并重新打开复核队列')}
 return r.json();
}
async function act(fn,msg=''){
 if(busy)return;
 busy=true;say(msg);controls();
 try{await fn()}catch(e){say(e.message,true);$('empty').textContent='加载失败，请重新选择试卷或查看右侧提示。'}
 finally{busy=false;controls()}
}
function controls(){
 const off=busy||!editable(),b=boxes[selected];
 for(const id of ['run','queue','leave','sample'])$(id).disabled=busy;
 for(const id of ['move','draw','kind','text','checked','issue','comment'])$(id).disabled=off;
 $('report').disabled=busy||!data||!!eventRow;
 $('submit').disabled=off||!changed()||!$('checked').checked;
 $('submit').textContent=eventRow?'提交修正':'上报并提交修正';
 $('undo').disabled=off||!historyStack.length;$('del').disabled=off||!b;
 $('export').disabled=$('train').disabled=busy;
 $('move').setAttribute('aria-pressed',!drawing);$('draw').setAttribute('aria-pressed',drawing);
 $('ocr').hidden=b?.k!==3;
 $('toolLabel').textContent=b?'所选框类别':'框选类型';
 $('hint').textContent=submitted?'已提交。可选中标注框查看内容。':!editable()?'评估页只供审计，不进入训练。':drawing?'在试卷上按住鼠标拖出新框。':b?'拖动框可移动，拖动四角可调整范围。':'漏检时点「补画框」，再拖动鼠标框住整道题。';
 $('tools').hidden=!data;
 $('confirm').hidden=!editable();
 $('switch').hidden=!data||['full','upload'].includes(data.split);
 $('feedback').hidden=!!eventRow;
 $('receipt').hidden=!eventRow;
 $('result').hidden=!submitted;
 $('train').hidden=!revision||training;$('export').hidden=!!revision||data?.split!=='full';
 if(eventRow){
   $('ls').textContent=eventRow.task?'Label Studio 任务 #'+eventRow.task+' ↗':'已保存审计记录';
   if(eventRow.task)$('ls').href='http://127.0.0.1:18081/projects/'+eventRow.project+'/data?task='+eventRow.task;
   else $('ls').removeAttribute('href');
   $('reason').textContent=eventRow.kind+' · '+(submitted?'已复核':eventRow.task?'待复核':'仅审计')+' '+(eventRow.comments.at(-1)||'');
 }
 if(submitted){
   $('resultTitle').textContent=revision?'已生成训练样本':'修正已提交';
   $('resultBody').textContent=revision?Object.entries(revision.boxes).map(([k,v])=>k+' '+v).join(' · ')+' · OCR '+revision.lines+' 行\n'+revision.page:data.split==='upload'?'外部图片待授权和数据审核，暂不用于训练。':'修正已保存至标注平台。';
 }
 const step=training?3:revision?2:data?1:0;
 document.querySelectorAll('.flow span').forEach((n,i)=>n.className=i===step?'on now':i<step?'on':'');
}
function size(){
 if(!data)return;
 const a=$('view'),w=Math.min(a.clientWidth-28,(a.clientHeight-28)*data.w/data.h)*zoom;
 $('sheet').style.width=w+'px';$('sheet').style.height=w*data.h/data.w+'px';
 paint();
}
new ResizeObserver(size).observe($('view'));
function scale(n){
 let v=$('view'),x=(v.scrollLeft+v.clientWidth/2)/v.scrollWidth,y=(v.scrollTop+v.clientHeight/2)/v.scrollHeight;
 zoom=Math.max(1,Math.min(6,n));size();v.scrollLeft=x*v.scrollWidth-v.clientWidth/2;v.scrollTop=y*v.scrollHeight-v.clientHeight/2;
}
$('wide').onclick=()=>{
 if(!data)return;
 scale(zoom*($('view').clientWidth-28)/$('sheet').getBoundingClientRect().width);
 $('view').scrollTo(0,0)
};
$('plus').onclick=()=>scale(zoom*1.4);$('minus').onclick=()=>scale(zoom/1.4);$('fit').onclick=()=>scale(1);
function paint(){
 const {width:w,height:h}=svg.getBoundingClientRect();
 svg.replaceChildren();svg.style.cursor=drawing?'crosshair':'default';
 function rect(x,y,width,height,stroke,fill,thick,i,corner,cursor){
  const el=document.createElementNS(svg.namespaceURI,'rect');
  for(const [k,v] of Object.entries({x,y,width,height,stroke,fill,'stroke-width':thick,'data-i':i,'data-corner':corner,cursor}))el.setAttribute(k,v);
  svg.append(el)
 }
 const order=boxes.map((b,i)=>i).filter(i=>layers[boxes[i].k]&&i!==selected);
 // Small regions stay clickable over large ones.
 const area=i=>{const [x,y,r,b]=boxes[i].xy;return (r-x)*(b-y)};
 order.sort((a,b)=>area(b)-area(a));
 if(boxes[selected])order.push(selected);
 for(const i of order){
  const b=boxes[i],on=i===selected,c=on?'#c53913':colors[b.k];
  const [x,y,r,t]=b.xy.map((v,j)=>v*(j%2?h:w)/100);
  rect(x,y,r-x,t-y,c,c+(on?'20':'09'),on?2.6:1.6,i,'',drawing?'crosshair':editable()?'move':'pointer');
  if(on&&editable())[[x,y],[r,y],[r,t],[x,t]].forEach(([a,d],j)=>rect(a-4,d-4,8,8,c,'white',2,i,j,j%2?'nesw-resize':'nwse-resize'))
 }
}
function refresh(){
 for(let i=0;i<4;i++){
  $('layer'+i).checked=layers[i];$('count'+i).textContent=names[i]+' '+boxes.filter(b=>b.k===i).length
 }
 const b=boxes[selected];
 if(b){$('kind').selectedIndex=b.k;$('text').value=b.text}
 paint();controls();
}
names.forEach((name,i)=>{
 const el=document.createElement('label');
 el.innerHTML='<input type="checkbox" id="layer'+i+'"><span id="count'+i+'"></span>';
 $('legend').append(el);$('layer'+i).style.accentColor=colors[i];
 $('layer'+i).onchange=e=>{layers[i]=e.target.checked;if(boxes[selected]?.k===i)selected=-1;refresh()}
});
function push(before=JSON.stringify(boxes)){
 historyStack.push(before);if(historyStack.length>80)historyStack.shift();$('checked').checked=false;say()
}
function coord(e){const a=svg.getBoundingClientRect();return [100*(e.clientX-a.left)/a.width,100*(e.clientY-a.top)/a.height].map(n=>Math.max(0,Math.min(100,n)))}
function mode(draw){drawing=draw;selected=-1;refresh()}
$('move').onclick=()=>mode(false);$('draw').onclick=()=>mode(true);
svg.onpointerdown=e=>{
 if(e.button!==0||busy||drag)return;
 let [x,y]=coord(e),before=JSON.stringify(boxes),corner=e.target.dataset.corner;
 if(drawing&&editable()){
  const k=$('kind').selectedIndex;layers[k]=true;
  selected=boxes.length;boxes.push({k,xy:[x,y,x,y],text:''});corner='2'
 }else selected=Number(e.target.dataset.i??-1);
 if(selected!==-1&&editable()){
  drag={x,y,xy:boxes[selected].xy.slice(),before,corner,pid:e.pointerId};
  svg.setPointerCapture(e.pointerId);
 }
 refresh()
};
svg.onpointermove=e=>{
 if(!drag||drag.pid!==e.pointerId)return;
 const [x,y]=coord(e),{xy:[a,b,r,t],corner}=drag;
 if(corner===''){
  const dx=Math.max(-a,Math.min(100-r,x-drag.x)),dy=Math.max(-b,Math.min(100-t,y-drag.y));
  boxes[selected].xy=[a+dx,b+dy,r+dx,t+dy].map(n=>Math.max(0,Math.min(100,n)));
 }else{
  const u=corner==='0'||corner==='3'?r:a,v=corner==='0'||corner==='1'?t:b;
  boxes[selected].xy=[Math.min(x,u),Math.min(y,v),Math.max(x,u),Math.max(y,v)]
 }
 paint()
};
svg.onpointerup=svg.onpointercancel=e=>{
 if(!drag||drag.pid!==e.pointerId)return;
 const [x,y,r,b]=boxes[selected].xy;
 if(e.type==='pointercancel'||r-x<.08||b-y<.08){boxes=JSON.parse(drag.before);selected=-1}
 else if(JSON.stringify(boxes)!==drag.before){push(drag.before);drawing=false}
 drag=null;refresh();
 if(boxes[selected]?.k===3)$('text').focus()
};
$('kind').onchange=()=>{
 const k=$('kind').selectedIndex;layers[k]=true;
 if(selected!==-1){push();boxes[selected].k=k;boxes[selected].text=''}refresh()
};
$('text').oninput=()=>{if(selected!==-1){push();boxes[selected].text=$('text').value;controls()}};
$('del').onclick=()=>{if(selected!==-1){push();boxes.splice(selected,1);mode(false)}};
$('undo').onclick=()=>{if(historyStack.length){boxes=JSON.parse(historyStack.pop());$('checked').checked=false;mode(false)}};
$('checked').onchange=controls;
document.addEventListener('keydown',e=>{
 if(/INPUT|SELECT|TEXTAREA/.test(e.target.tagName)||drag||$('list').open)return;
 if(e.key==='Delete'||e.key==='Backspace'){$('del').click();e.preventDefault()}
 if((e.metaKey||e.ctrlKey)&&e.key==='z'){$('undo').click();e.preventDefault()}
 if(e.key==='Escape'){e.preventDefault();if(drawing||selected>=0)mode(false);else $('leave').click()}
});
async function load(p,e=null,done=false,rev=null){
 const url='/image/'+p.uid,img=new Image();img.src=url;await img.decode();
 clearTimeout(timer);data=p;training=false;eventRow=e;submitted=done;revision=rev;
 boxes=structuredClone(p.boxes);historyStack=[];zoom=1;drag=null;
 layers.splice(0,4,true,true,true,false);
 $('paper').src=url;$('sheet').hidden=false;$('empty').hidden=true;
 $('name').textContent=({full:'训练卷 ',test:'测试卷 ',val:'验证卷 ',upload:'导入图片',near_duplicate:'近重复页'}[p.split]||'试卷 ')+(p.source||'');
 $('version').textContent=p.tag;
 $('sample').querySelector('[data-extra]')?.remove();
 if(!state.examples.includes(p.source)){
  const opt=new Option($('name').textContent,'');opt.disabled=true;opt.dataset.extra='1';$('sample').prepend(opt)
 }
 $('sample').value=state.examples.includes(p.source)?p.source:'';
 $('run').textContent=state.examples.includes(p.source)?'开始识别':'选择试卷识别';
 $('meta').textContent=boxes.filter(b=>b.k<3).length+' 个版面框 · '+boxes.filter(b=>b.k===3).length+(done?' 个文字行':' 个预标文字行');
 $('issue').value=e?.kind||'漏检';$('comment').value=e?.comments.at(-1)||'';
 $('kind').selectedIndex=0;$('checked').checked=false;$('trainState').textContent='';
 $('view').scrollTo(0,0);$('train').textContent='启动复训与验证';
 say();mode(false);size();
 document.querySelector('aside').scrollTop=0;
 if(rev)poll(e.task);
}
async function openTask(n){const t=await request('task/'+n);await load(t.page,t.event,t.submitted,t.revision)}
async function recognize(key,file){
 const form=new FormData();if(file)form.append('file',file);else form.append('key',key);
 $('empty').textContent='正在识别试卷与文字…';say('正在运行工作台模型…');
 await load(await request('recognize',form))
}
$('sample').onchange=()=>{$('run').textContent='开始识别'};
$('run').onclick=()=>{if(!$('sample').value){$('sample').focus();say('请先在顶部选择一张试卷');return}if(warn())act(()=>recognize($('sample').value||'051'))};
$('switch').onclick=()=>act(()=>recognize('051'));
async function queue(){
 state=await request('status');$('rows').replaceChildren();
 for(const e of state.tasks){
  const r=document.createElement('div'),info=document.createElement('div'),s=document.createElement('small'),btn=document.createElement('button');
  r.className='row';info.textContent=(e.source||'外部图片')+' · '+e.kind+'　'+e.model;
  s.textContent=(e.task?'#'+e.task+'　':'')+({pending:'待复核',reviewed:'已复核',audit:'仅审计',correct:'正确',queued:'等待同步'}[e.status]||e.status);
  info.append(s);btn.textContent=e.status==='pending'?'修正标注':'查看记录';btn.disabled=!e.task;
  btn.onclick=()=>{if(!warn())return;$('list').close();act(()=>openTask(e.task),'正在读取标注…')};r.append(info,btn);$('rows').append(r);
 }
 if(!state.tasks.length)$('rows').textContent='还没有复核任务';
 $('list').showModal()
}
$('queue').onclick=()=>act(queue);
$('history').hidden=parent===window;
$('history').onclick=()=>notify('history');
$('list').addEventListener('close',()=>{if(!data&&!busy)notify('close')});
async function report(){
 const e=await request('report',{uid:data.uid,kind:$('issue').value,comment:$('comment').value.trim()});
 eventRow=e;
 if(e.task){
  const t=await request('task/'+e.task);
  if(t.submitted){await load(t.page,t.event,true,t.revision);say('同一问题已有复核结果，已打开原记录。');return}
  if(t.page.uid!==data.uid){
   if(JSON.stringify(data.boxes)!==JSON.stringify(t.page.boxes)){await load(t.page,t.event);throw Error('该问题已存在，已切换到原任务，请核对后再提交。')}
   data=t.page;
  }
 }
 say(e.task?'已加入复核队列，可继续修正。':'已保存审计记录。');
 notify('reported');
}
$('report').onclick=()=>act(report,'正在创建复核任务…');
async function build(){
 const n=eventRow.task;
 say('正在生成检测标签和 OCR 训练样本…');
 revision=await request('export/'+n,{});say();controls();notify('submitted');
 $('result').scrollIntoView({block:'nearest'})
}
$('export').onclick=()=>act(build);
$('submit').onclick=()=>act(async()=>{
 const empty=boxes.findIndex(b=>b.k===3&&!b.text.trim());
 if(empty>=0){selected=empty;layers[3]=true;refresh();throw Error('请填写空白的文字行或删除这个框')}
 if(!boxes.some(b=>b.k<3))throw Error('请至少保留一个版面框');
 if(!eventRow)await report();
 if(submitted||!$('checked').checked)return;
 const t=await request('submit/'+eventRow.task,{uid:data.uid,checked:true,boxes});
 await load(t.page,t.event,t.submitted,t.revision);
 notify('submitted');
 if(data.split==='full')await build();
},'提交中，请稍候…');
async function poll(n){
 clearTimeout(timer);
 try{
  const j=await request('job/'+n);if(!j||eventRow?.task!==n)return;
  const done=j.state==='done',run=j.state==='running';
  $('trainState').textContent=j.parent+' → '+j.tag+' · '+(run?'正在训练和验证，离开页面后仍会继续。':done?'验证集 mAP50 变化 '+(100*j.gate.delta_ap).toFixed(2)+' 个百分点，'+(j.gate.eligible.includes(j.tag)?'通过发布门槛。':'未通过发布门槛。'):'复训失败，请检查训练日志。');
  training=run||done;$('train').hidden=training;
  if(run)timer=setTimeout(()=>poll(n),3500);
  if(run||done)document.querySelectorAll('.flow span').forEach((el,i)=>el.className=i===3?'on now':'on');
 }catch{say('读取复训进度失败，请稍后重新打开任务。',true)}
}
$('train').onclick=()=>{
 if(confirm('使用这份已复核的训练卷启动实际复训与验证？可能需要几分钟，完成后不会自动发布。'))act(async()=>{
  const n=eventRow.task;await request('train/'+n,{});await poll(n);say()
 },'正在启动复训…')
};
function notify(type){
 if(parent!==window)parent.postMessage({pm:type,task:eventRow?.task,status:eventRow?.status},'*')
}
$('leave').onclick=()=>{
 if(!warn())return;
 if(parent!==window)notify('close');else location.href='/demo#p10'
};
addEventListener('beforeunload',e=>{if(!saved()){e.preventDefault();e.returnValue=''}});
async function boot(){
 state=await request('status');
 for(const k of state.examples)$('sample').add(new Option(({full:'训练卷 ',test:'测试卷 ',val:'验证卷 '}[state.splits[k]]||'试卷 ')+k,k));
 $('sample').value='051';
 if(params.has('queue'))return queue();
 if(params.has('task'))return openTask(params.get('task'));
 if(params.has('uid'))await load(await request('page/'+params.get('uid')));
 else if(params.has('live')){
   const pred=await new Promise(resolve=>{
    const read=e=>{if(e.source===parent&&e.data?.pred){removeEventListener('message',read);resolve(e.data.pred)}};
    addEventListener('message',read);notify('live')
   });
   await load(await request('gallery',pred))
 }else if(params.has('gallery'))await load(await request('gallery',{key:params.get('gallery'),mode:params.get('mode')}));
 else if(params.has('file')){
   const f=await new Promise(resolve=>{
    addEventListener('message',e=>{if(e.source===parent&&e.data?.file instanceof Blob)resolve(e.data.file)},{once:true});
    notify('file')
   });
   await recognize(null,f)
 }else await recognize(params.get('sample')||'051');
 if(params.has('wide')){
  scale(zoom*($('view').clientWidth-28)/$('sheet').getBoundingClientRect().width);
  $('view').scrollTo(0,0)
 }
 if(params.get('issue'))$('issue').value=params.get('issue');
 if(params.get('comment'))$('comment').value=params.get('comment');

}
addEventListener('message',e=>{if(e.source===parent&&e.data?.pm==='leave')$('leave').click()});
notify('ready');
act(boot);
