'use strict'
const {test}=require('node:test')
const assert=require('node:assert/strict')
const Module=require('node:module')
const {EventEmitter}=require('node:events')

// 两次载入分开核对启动开关，预览窗口的可见性独立于游戏窗口和用户开关。
function loadEngine(mode){
  const file=require.resolve('../electron/engine.cjs')
  const before=process.env.ASURA_BACKGROUND,load=Module._load
  try{
    if(mode===undefined)delete process.env.ASURA_BACKGROUND
    else process.env.ASURA_BACKGROUND=mode
    Module._load=function(name,...args){
      return name==='electron'?{}:load.call(this,name,...args)
    }
    delete require.cache[file]
    return require(file)
  }finally{
    Module._load=load
    if(before===undefined)delete process.env.ASURA_BACKGROUND
    else process.env.ASURA_BACKGROUND=before
  }
}

function scene(mode){
  const {Engine,previewUpdate}=loadEngine(mode)
  const ui={visible:true,minimized:false,destroyed:false,
    isVisible(){return this.visible},isMinimized(){return this.minimized},
    isDestroyed(){return this.destroyed}}
  const raw=Buffer.alloc(1152*720*4,43)
  const writes=[],messages=[],encoded=[],events=[]
  const engine=new Engine({game:new EventEmitter(),previewWindow:ui,emit:(kind,value)=>{
    events.push(kind)
    if(previewUpdate(kind,ui))messages.push([kind,value])
  }})
  engine.preview=true
  engine.guard=run=>run===engine.run
  let number=0
  const frame=()=>({id:++number,isEmpty:()=>false,getSize:()=>({width:1152,height:720}),
    toBitmap:()=>raw,resize(opts){
      assert.deepEqual(opts,{width:768,height:480,quality:'good'})
      encoded.push(this.id)
      return {toJPEG:quality=>{assert.equal(quality,82);return Buffer.from([this.id])}}
    }})
  const run=engine.run={frames:0,child:{stdin:{write:b=>writes.push(b)}},verified:true,
    surface:{capture:async()=>frame()}}
  const capture=()=>engine.handle(run,{op:'capture'})
  const clock=()=>engine.handle(run,{op:'event',kind:'clock',value:['discard',4,12,false,false]})
  return {engine,ui,run,capture,clock,frame,raw,writes,messages,encoded,events}
}

test('预览最小化或隐藏时停编码及预览分发，恢复用新图，识别原图和面板读秒持续',async t=>{
  let now=1000
  t.mock.method(Date,'now',()=>now)
  const {engine,ui,run,capture,clock,raw,writes,messages,encoded,events}=scene()
  for(const [visible,minimized] of [[true,false],[true,true],[false,false],[false,true],[true,false]]){
    Object.assign(ui,{visible,minimized})
    await capture()
    await clock()
    engine.emit('pointer',{x:20,y:30})
    now+=110
  }
  assert.equal(engine.preview,true)
  assert.equal(run.frames,5)
  assert.equal(writes.length,10)
  for(let i=0;i<10;i+=2){
    assert.equal(writes[i],'BGRA\n')
    assert.equal(writes[i+1],raw)
  }
  assert.deepEqual(encoded,[1,5])
  assert.deepEqual(messages.map(([kind])=>kind),['preview','clock','pointer','preview','clock','pointer'])
  assert.equal(events.filter(kind=>kind==='clock').length,5)
  await capture()
  await capture()
  assert.deepEqual(encoded,[1,5,6]) // 原有预览限频
  engine.preview=false
  now+=110
  await capture()
  assert.deepEqual(encoded,[1,5,6])
})

test('取图途中最小化不做缩图，隐藏时仍可清除旧任务画面',async()=>{
  const {engine,ui,run,capture,frame,writes,encoded,messages}=scene('1')
  let finish
  run.surface.capture=()=>new Promise(resolve=>{finish=resolve})
  const pending=capture()
  ui.minimized=true
  finish(frame())
  await pending
  assert.equal(writes.length,2)
  assert.equal(encoded.length,0)
  engine.emit('returned',{})
  engine.emit('clear')
  assert.deepEqual(messages.map(([kind])=>kind),['returned','clear'])
  ui.destroyed=true
  engine.emit('clear')
  assert.equal(messages.length,2)
})

test('接管时迟到的图既不送识别也不允许预览',async()=>{
  const {engine,run,capture,frame,writes,encoded}=scene('1')
  let finish
  run.surface.capture=()=>new Promise(resolve=>{finish=resolve})
  const pending=capture()
  engine.run=null
  finish(frame())
  await pending
  assert.equal(writes.length,0)
  assert.equal(encoded.length,0)
})

test('关闭后台优化仍沿用原来只看预览开关的行为',async()=>{
  const {ui,capture,clock,encoded,messages}=scene('0')
  ui.minimized=true
  ui.visible=false
  await capture()
  await clock()
  assert.deepEqual(encoded,[1])
  assert.deepEqual(messages.map(([kind])=>kind),['preview','clock'])
})
