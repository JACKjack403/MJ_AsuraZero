'use strict'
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

// 挂起截图请求而不立即拒绝，才能模拟等待已返回、底层取图仍占用通道的情况。
test('两次原生截图及协议兜底都阻塞时，按时退回，不积压请求，不消费旧帧',async()=>{
  const answers=[],replies=[]
  const s=Object.create(Surface.prototype)
  const blocked=()=>new Promise(resolve=>answers.push(resolve))
  Object.assign(s,{check(){},win:{getContentSize:()=>[1152,720]},lastSize:'1152x720',
    wc:{capturePage:blocked},command:blocked,log(){},lastFrame:12})
  const r={surface:s,verified:true,frames:0,down:false,child:{stdin:{write:b=>replies.push(b)}}}
  const capture=()=>Engine.prototype.handle.call({guard:()=>true},r,{op:'capture',waiting:true})
  const start=performance.now()
  await capture()
  assert.ok(performance.now()-start<5000)
  assert.deepEqual(replies,['RETRY_FRAME\n'])
  assert.equal(s.lastFrame,0)
  await capture()
  assert.equal(answers.length,3)
  for(const resolve of answers)resolve({getSize(){throw Error('迟到帧被读取')}})
  await new Promise(resolve=>setImmediate(resolve))
  s.wc.capturePage=async()=>({getSize:()=>({width:1152,height:720}),isEmpty:()=>false,
    toBitmap:()=>Buffer.alloc(1152*720*4,7)})
  await capture()
  assert.deepEqual(replies.slice(0,3),['RETRY_FRAME\n','RETRY_FRAME\n','BGRA\n'])
  assert.equal(replies[3][0],7)
  assert.equal(r.frames,1)
})

test('等待截图途中失去窗口权限仍立即拒绝',async()=>{
  const surface=Object.assign(Object.create(Surface.prototype),{
    capture:async()=>{throw Error('已接管')}
  })
  const r={verified:true,down:false,child:{},surface}
  await assert.rejects(Engine.prototype.handle.call({guard:()=>true},r,{op:'capture',waiting:true}),/已接管/)
})

test('首桌未核验、按键未松开或普通采集时不请求等待重试',async()=>{
  for(const [verified,down,waiting] of [[false,false,true],[true,true,true],[true,false,false]]){
    const r={verified,down,child:{},surface:{capture:async enabled=>{
      assert.equal(enabled,false)
      throw Error('拒绝')
    }}}
    await assert.rejects(Engine.prototype.handle.call({guard:()=>true},r,{op:'capture',waiting}),/拒绝/)
  }
})

function waitingTable(t){
  let now=100
  t.mock.method(performance,'now',()=>now)
  const tick=ms=>{now+=ms}
  const replies=[],events=[]
  const engine=Object.create(Engine.prototype)
  engine.guard=r=>engine.run===r
  const s=Object.create(Surface.prototype)
  const r=engine.run={surface:s,verified:true,frames:0,down:false,child:{stdin:{write:b=>replies.push(b)}}}
  const frame=value=>({getSize:()=>({width:1152,height:720}),isEmpty:()=>false,
    toBitmap:()=>Buffer.alloc(1152*720*4,value)})
  Object.assign(s,{run:r,engine,win:{getContentSize:()=>[1152,720]},lastSize:'1152x720',
    wc:{capturePage:async()=>frame(42)},log:(event,data)=>events.push({event,...data})})
  const capture=(opts={})=>engine.handle(r,{op:'capture',waiting:true,...opts})
  return {s,r,engine,tick,replies,events,frame,capture}
}

test('三路真实悬挂后，下轮取全新帧，此后连续轮询不中断，原通道释放优先恢复',async t=>{
  const {s,r,tick,replies,events,frame,capture}=waitingTable(t)
  const pending=[]
  s.wc.capturePage=s.command=()=>new Promise(resolve=>pending.push(resolve))
  await capture()
  assert.equal(pending.length,3)
  assert.deepEqual(events.map(e=>e.result),['timeout','timeout','timeout'])
  let shots=0
  s.wc.capturePage=async()=>frame(40+(++shots))
  await capture()
  assert.deepEqual(replies,['RETRY_FRAME\n','RETRY_FRAME\n'])
  assert.equal(shots,0)
  tick(850)
  for(let i=1;i<=3;i++){
    await capture()
    assert.equal(replies.at(-2),'BGRA\n')
    assert.equal(replies.at(-1)[0],40+i)
    assert.equal(events.at(-1).via,'waitProbe')
    tick(135)
  }
  const stamp=s.lastFrame
  pending[0]({getSize(){throw Error('不可使用迟到截图')}})
  await new Promise(resolve=>setImmediate(resolve))
  assert.equal(s.lastFrame,stamp)
  assert.equal(events.at(-1).event,'capture_late')
  assert.equal(r.frames,3)
  await capture()
  assert.equal(replies.at(-1)[0],44)
  assert.equal(r.frames,4)
  assert.equal(events.filter(e=>e.via==='waitProbe').length,3)
  assert.equal(s.busy.size,2)
})

test('备用也悬挂时，207 次轮询不积压，旧帧不能放行，释放后必须重新截图',async t=>{
  const {s,r,tick,replies,events,frame,capture}=waitingTable(t)
  s.busy=new Set([0,1,'protocol'])
  let shots=0,late
  s.wc.capturePage=()=>{shots++;return new Promise(resolve=>{late=resolve})}
  await capture()
  assert.equal(events.at(-1).result,'timeout')
  for(let i=0;i<207;i++){
    tick(850)
    await capture()
  }
  assert.equal(events.at(-1).result,'busy')
  assert.equal(shots,1)
  assert.equal(s.busy.size,4)
  late(frame(70))
  await new Promise(resolve=>setImmediate(resolve))
  assert.equal(s.lastFrame,0)
  assert.equal(r.frames,0)
  assert.ok(replies.every(v=>v==='RETRY_FRAME\n'))
  assert.equal(events.at(-1).event,'capture_late')
  s.wc.capturePage=async()=>frame(71)
  tick(850)
  await capture()
  assert.equal(replies.at(-1)[0],71)
})

test('三路立即拒绝不会误诊为占用，下一轮正常取图，不追加探测',async t=>{
  const {s,tick,replies,events,frame,capture}=waitingTable(t)
  let shots=0
  s.wc.capturePage=s.command=async()=>{shots++;throw Error('拒绝')}
  await capture()
  assert.equal(shots,3)
  assert.deepEqual(events.map(e=>e.result),['rejected','rejected','rejected'])
  assert.equal(s.busy.size,0)
  s.wc.capturePage=async()=>frame(42)
  tick(850)
  await capture()
  assert.equal(replies.at(-1)[0],42)
  assert.equal(events.length,3)
})

test('备用取图不接受黑屏、错误格式/尺寸、过期帧，期间窗口或授权变化不能放行',async t=>{
  for(const reason of ['black','size','format','late','resize','dirty','down','stop']){
    const {s,r,engine,tick,replies,frame,capture}=waitingTable(t)
    s.busy=new Set([0,1,'protocol'])
    s.wc.capturePage=async()=>{
      if(reason==='stop')engine.run=null
      if(reason==='dirty')s.dirty=true
      if(reason==='resize')s.win.getContentSize=()=>[960,600]
      if(reason==='down')r.down=true
      if(reason==='late')tick(350)
      if(reason==='size')return {...frame(42),getSize:()=>({width:999,height:720})}
      if(reason==='format')return {...frame(42),toBitmap:()=>Buffer.alloc(27)}
      return frame(reason==='black'?0:42)
    }
    if(reason==='stop')await assert.rejects(capture(),/接管/)
    else await capture()
    assert.equal(s.lastFrame,0,reason)
    assert.equal(r.frames,0,reason)
    assert.deepEqual(replies,reason==='stop'?[]:['RETRY_FRAME\n'],reason)
  }
})

test('匹配和双帧刷新不借备用通道，未核验、按键在途和主动取图沿用原流程',async t=>{
  for(const state of ['matching','paint','unverified','down','active']){
    const {s,r,replies,events,frame,capture}=waitingTable(t)
    s.busy=new Set([0,1,'protocol'])
    let shots=0
    s.wc.capturePage=async()=>{shots++;return frame(42)}
    if(state==='paint'){
      r.paint={start:100,stage:'move'}
      s.wc.executeJavaScriptInIsolatedWorld=async()=>15
    }
    if(state==='down')r.down=true
    if(state==='unverified')r.verified=false
    await capture({waiting:state!=='active',matching:state==='matching'})
    if(state==='matching'||state==='paint'){
      assert.equal(shots,0)
      assert.deepEqual(replies,['RETRY_FRAME\n'])
      if(state==='paint')assert.equal(r.paint.start,100)
    }else{
      assert.equal(shots,1)
      assert.equal(replies[0],'BGRA\n')
    }
    assert.ok(!events.some(e=>e.via==='waitProbe'||e.event==='capture_probe'))
  }
})
