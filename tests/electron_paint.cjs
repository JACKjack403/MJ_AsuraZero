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

function scene(){
  const replies=[],inputs=[],events=[]
  const engine=Object.create(Engine.prototype)
  engine.guard=r=>engine.run===r
  engine.emit=()=>{}
  const s=Object.create(Surface.prototype)
  const r=engine.run={verified:true,surface:s,down:false,presses:0,frames:0,
    child:{stdin:{write:b=>replies.push(b)}},position:{x:500,y:420}}
  const frame={getSize:()=>({width:1152,height:720}),isEmpty:()=>false,
    toBitmap:()=>Buffer.alloc(1152*720*4,42)}
  Object.assign(s,{engine,run:r,win:{getContentSize:()=>[1152,720]},lastSize:'1152x720',
    lastFrame:performance.now(),log:(event,data)=>events.push({event,...data}),
    measure:async()=>[1152,720,1,1,1152,720,0,0,true,'visible'],
    wc:{executeJavaScriptInIsolatedWorld:async()=>16,capturePage:async()=>frame},
    command:async(_,p)=>{
      inputs.push(p.type)
      const ack=type=>s.ack.push({...r.position,type,trusted:true,focus:true})
      if(p.type==='mousePressed')ack('mousedown')
      else {ack('mouseup');ack('click')}
    }})
  const send=(op,opts)=>engine.handle(r,{op,...opts})
  return {s,r,engine,send,replies,inputs,events,frame}
}

test('退场等对手时移动后绘制超时，撤销旧帧，下一次成功只交新图',async()=>{
  const {s,send,replies,inputs,r,events}=scene()
  s.moved=true
  const paints=[-1,-1,16]
  s.wc.executeJavaScriptInIsolatedWorld=async()=>paints.shift()
  await send('capture',{waiting:true})
  assert.equal(s.lastFrame,0)
  await send('capture',{waiting:true})
  assert.deepEqual(replies,['RETRY_FRAME\n','RETRY_FRAME\n'])
  await send('capture',{waiting:true})
  assert.equal(replies[2],'BGRA\n')
  assert.equal(replies[3][0],42)
  assert.equal(r.frames,1)
  assert.equal(paints.length,0)
  assert.deepEqual(inputs,[])
  assert.deepEqual(events.map(e=>e.event),['paint_timeout','paint_recovered'])
})

test('按下前主动截图连续慢帧，重查双帧后才允许重新识别，未代发按键',async()=>{
  const {s,send,replies,inputs}=scene()
  s.moved=true
  const paints=[-1,-1,16]
  s.wc.executeJavaScriptInIsolatedWorld=async()=>paints.shift()
  await send('capture')
  assert.equal(replies[0],'BGRA\n')
  assert.equal(paints.length,0)
  assert.deepEqual(inputs,[])
})

for(const stage of ['down','up','both']){
  test(stage+' 绘制超时不重发按键，原按下只松开一次，重新取图',async()=>{
    const {s,send,replies,inputs,r}=scene()
    const paints=[stage==='up'?16:-1,stage==='down'?16:-1,-1,16]
    s.wc.executeJavaScriptInIsolatedWorld=async()=>paints.shift()
    await send('down')
    assert.equal(r.down,true)
    assert.equal(paints.length,3)
    await send('up')
    assert.equal(r.down,false)
    assert.equal(s.lastFrame,0)
    assert.equal(r.presses,1)
    await assert.rejects(send('down'),/失效/)
    await send('capture')
    assert.equal(paints.length,0)
    assert.deepEqual(replies.slice(0,3),['OK\n','OK\n','BGRA\n'])
    assert.deepEqual(inputs,['mousePressed','mouseReleased'])
  })
}

test('网页定时器也阻塞时仍能返回，不积压绘制请求，不采用迟到结果',async()=>{
  const {s,send,replies}=scene()
  let calls=0,late
  s.moved=true
  s.wc.executeJavaScriptInIsolatedWorld=()=>{calls++;return new Promise(resolve=>{late=resolve})}
  await send('capture',{waiting:true})
  await send('capture',{waiting:true})
  assert.equal(calls,1)
  late(16)
  await new Promise(resolve=>setImmediate(resolve))
  s.wc.executeJavaScriptInIsolatedWorld=async()=>{calls++;return 22}
  await send('capture',{waiting:true})
  assert.equal(calls,2)
  assert.deepEqual(replies.slice(0,3),['RETRY_FRAME\n','RETRY_FRAME\n','BGRA\n'])
})

test('首个请求计时，29.9 秒可恢复，满 30 秒拒绝迟到帧。匹配仍由外层 180 秒控制',async t=>{
  let now=100
  t.mock.method(performance,'now',()=>now)
  for(const [ms,matching] of [[29900,false],[30000,false],[31000,true]]){
    const {s,send,replies,r,engine}=scene()
    s.moved=true
    const capture=()=>send('capture',{waiting:true,matching})
    const start=now
    s.wc.executeJavaScriptInIsolatedWorld=async()=>{now+=280;return -1}
    await capture()
    now=start+21000
    await capture()
    // 匹配取图在 3.2 秒内返回重试，识别端继续轮询。只有主动取图可长时间无消息。
    if(!matching)r.last=Date.now()-22000
    engine.stop=reason=>assert.fail(reason)
    engine.watch(r)
    s.wc.executeJavaScriptInIsolatedWorld=async()=>16
    now=start+ms
    if(ms>=30000&&!matching){
      await assert.rejects(capture(),/30 秒/)
      assert.equal(r.frames,0)
    }else{
      await capture()
      assert.equal(replies[2],'BGRA\n')
      assert.equal(r.frames,1)
      engine.watch(r)
    }
  }
})

test('卡死时守护独立到期，普通无响应和首桌核验仍保留短时限',async t=>{
  let now=100
  t.mock.method(performance,'now',()=>now)
  const {engine,r,s,send}=scene()
  const stops=[]
  engine.stop=reason=>stops.push(reason)
  s.moved=true
  s.wc.executeJavaScriptInIsolatedWorld=async()=>-1
  await send('capture',{waiting:true})
  now+=29999
  engine.watch(r)
  assert.equal(stops.length,0)
  now++
  engine.watch(r)
  assert.match(stops.pop(),/30 秒/)
  const ordinary=scene()
  ordinary.engine.stop=engine.stop
  ordinary.r.last=Date.now()-5600
  ordinary.engine.watch(ordinary.r)
  assert.match(stops.pop(),/截图或识别超时/)
  ordinary.r.verified=false
  ordinary.r.start=now-6600
  ordinary.engine.watch(ordinary.r)
  assert.match(stops.pop(),/未确认修罗牌桌/)
})

test('双帧已恢复但取图未返回时继续沿用起点，不得提前清除故障',async t=>{
  let now=100
  t.mock.method(performance,'now',()=>now)
  const {s,send,replies}=scene()
  s.moved=true
  s.wc.executeJavaScriptInIsolatedWorld=async()=>-1
  const capture=()=>send('capture',{waiting:true})
  await capture()
  now+=22000
  s.wc.executeJavaScriptInIsolatedWorld=async()=>16
  s.wc.capturePage=async()=>null
  s.command=async()=>null
  await capture()
  assert.equal(s.lastFrame,0)
  now+=8000
  await assert.rejects(capture(),/30 秒/)
  assert.deepEqual(replies,['RETRY_FRAME\n','RETRY_FRAME\n'])
})

test('恢复期间手动接管立即中止，无迟到帧和按键',async()=>{
  const {engine,s,send,inputs,replies}=scene()
  s.moved=true
  const paints=[-1,16]
  s.wc.executeJavaScriptInIsolatedWorld=async()=>{
    if(paints.length===1)engine.run=null
    return paints.shift()
  }
  await assert.rejects(send('capture'),/接管/)
  assert.deepEqual(inputs,[])
  assert.deepEqual(replies,[])
})
