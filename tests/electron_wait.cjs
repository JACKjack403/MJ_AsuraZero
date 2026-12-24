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
