'use strict'
// node --test tests/electron_settlement.cjs    不启动浏览器或接触真实输入。
const {test}=require('node:test')
const assert=require('node:assert/strict')
const Module=require('node:module')
const load=Module._load
Module._load=function(name,...args){
  return name==='electron'?{}:load.call(this,name,...args)
}
const {Surface}=require('../electron/surface.cjs')
const {Engine}=require('../electron/engine.cjs')
Module._load=load

function scene(){
  const messages=[],calls=[],logs=[]
  const s=Object.create(Surface.prototype)
  const r={verified:true,surface:s,down:false,position:{x:1048,y:634},
    child:{stdin:{write:text=>messages.push(text)}}}
  const viewport=[1152,720,1,1,1152,720,0,0,true,'visible']
  Object.assign(s,{run:r,check(){},win:{getContentSize:()=>[1152,720]},lastSize:'1152x720',
    lastFrame:performance.now()-1050,measure:async()=>viewport,
    command:async(...args)=>{calls.push(args)},log:(...args)=>logs.push(args)})
  const down=(settlement,stage)=>Engine.prototype.handle.call({guard:()=>true},r,{op:'down',settlement,stage})
  return {down,messages,calls,logs,r,s,viewport}
}

// 在按下前切换帧的新鲜度。退回复核和按键成功的回执必须区分，否则结算步骤会被提前记账。
test('过期结算帧只退回，绝不发按键或成功回执',async()=>{
  const {down,messages,calls,logs,r}=scene()
  await down(true)
  assert.deepEqual(messages,['RECHECK\n'])
  assert.deepEqual(logs[0][1].reasons,['stale'])
  assert.equal(r.down,false)
  assert.equal(calls.length,0)
})
test('换牌帧过期仅要求重查，禁止无图复用或忽略其他风险',async()=>{
  const {down,messages,calls,logs,r,s}=scene()
  s.lastFrame=performance.now()-974
  await down(false,'exchange')
  assert.deepEqual(messages,['RECHECK\n'])
  assert.equal(logs[0][1].stage,'exchange')
  assert.equal(r.down,false)
  assert.equal(s.lastFrame,0)
  await assert.rejects(down(false,'exchange'),/失效/)
  assert.equal(calls.length,0)
  for(const reason of ['dirty','moved','paint','focus','resize','unknown']){
    const t=scene()
    if(reason==='paint')t.r.paint={}
    else if(reason==='focus')t.viewport[8]=false
    else if(reason==='resize')t.viewport[0]=1280
    else t.s[reason]=true
    await assert.rejects(t.down(false,reason==='unknown'?'other':'exchange'),/失效/)
    assert.equal(t.messages.length+t.calls.length,0)
  }
})
test('尺寸事件后撤回，不能使用旧坐标',async()=>{
  const {s,down,messages,calls}=scene()
  s.lastFrame=performance.now()
  s.dirty=true
  await down(true)
  assert.deepEqual(messages,['RECHECK\n'])
  assert.equal(calls.length,0)
})
test('续局确认刚过 950ms 仍只撤回，失焦或移动时不授予重试',async()=>{
  const {down,messages,calls,r,s}=scene()
  r.position={x:467,y:512}
  s.lastFrame=performance.now()-950.1
  await down(false,'rematch')
  assert.deepEqual(messages,['RECHECK\n'])
  assert.equal(r.down,false)
  assert.equal(calls.length,0)
  for(const reason of ['focus','moved']){
    const t=scene()
    if(reason==='focus')t.viewport[8]=false
    else t.s.moved=true
    await assert.rejects(t.down(false,'rematch'),/失效/)
    assert.equal(t.messages.length+t.calls.length,0)
  }
})
test('礼物翻页 1384ms 过期只撤回未发出的操作，其他拦截仍停止',async()=>{
  const {s,r,down,calls,logs,messages}=scene()
  r.position={x:579,y:545}
  s.lastFrame=performance.now()-1384
  await down(false,'reward')
  assert.deepEqual(messages,['RECHECK\n'])
  assert.deepEqual(logs[0][1].reasons,['stale'])
  assert.equal(s.lastFrame,0)
  assert.equal(r.down,false)
  assert.equal(calls.length,0)
  for(const reason of ['dirty','moved','paint','focus','missing','reconnect']){
    const t=scene()
    if(reason==='paint')t.r.paint={}
    else if(reason==='focus')t.viewport[8]=false
    else if(reason==='missing')t.s.lastFrame=0
    else t.s[reason]=true
    await assert.rejects(t.down(false,reason==='reconnect'?'reconnect':'reward'),/失效/)
    assert.equal(t.messages.length+t.calls.length,0)
  }
})
test('失焦、视口改变和局内过期帧依旧硬停止',async()=>{
  for(const field of [8,0,null]){
    const {viewport,down,messages,calls}=scene()
    if(field!==null)viewport[field]=0
    await assert.rejects(down(field!==null),/失效/)
    assert.equal(messages.length+calls.length,0)
  }
})
