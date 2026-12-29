const {test}=require('node:test'),assert=require('node:assert/strict')
const {session,commit,finish}=require('./timing.js')
const box={x:1,y:2,w:3,h:4,c:0}
test('opening, prefill, clicking and unchanged drag are untimed',()=>{
 const s=session([box]);assert.equal(s.start,null)
 commit(s,[box],'move',500);assert.equal(s.start,null)
 assert.equal(finish(s,30000).first,'unchanged')
})
test('draw starts at pointer down, survives reload and ends on click',()=>{
 const s=session([]);commit(s,[box],'draw',40500);commit(s,[box,box],'draw',47500)
 let restored=JSON.parse(JSON.stringify(s))
 assert.equal(finish(restored,50000).start,40500)
 assert.equal(finish(restored,50000).end,50000)
})
for(const kind of ['move','resize','label','delete']){
 test(kind+' starts at initial change',()=>{
 const s=session([box]);commit(s,kind==='delete'?[]:[{...box,x:5}],kind,20000)
 assert.equal(s.start,20000);assert.equal(s.first,kind)
 })
}
