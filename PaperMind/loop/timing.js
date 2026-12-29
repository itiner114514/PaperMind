// Commit only effective mutations. A successful drag is timed from pointerdown, not pointerup.
function session(boxes) {return {boxes,first:null,start:null}}
function commit(state,boxes,kind,initialMs){
  if(JSON.stringify(state.boxes)===JSON.stringify(boxes))return false;
  if(state.start===null){state.start=initialMs;state.first=kind}
  state.boxes=boxes;return true;
}
function finish(state,end){
  return {boxes:state.boxes,first:state.first||'unchanged',start:state.start||0,end};
}
if(typeof module!=='undefined')module.exports={session,commit,finish};
