// 此模式仅验证官网启动画面，不触发开始，也不生成登录页截图。
const fs=require('node:fs'),path=require('node:path')
const assert=require('node:assert/strict')
module.exports=async ({game,ui,engine,hotkey,loaded})=>{
  const wc=game.webContents
  assert(loaded&&hotkey,'官网地址或接管热键不可用')
  const start=performance.now()
  // 等待画布和引擎就绪期间持续确认任务没有启动，避免把在线启动检查误当成离线自检。
  while(performance.now()-start<180000){
    await new Promise(r=>setTimeout(r,2500))
    assert(!engine.run&&!game.isVisible())
    const state=await wc.executeJavaScript('({size:[innerWidth,innerHeight],visibility:document.visibilityState,canvas:!!document.querySelector("canvas")})')
    if(!state.canvas||!engine.ready)continue
    const img=await wc.capturePage()
    assert.deepEqual(img.getSize(),{width:1152,height:720})
    const buf=img.crop({x:738,y:393,width:230,height:50}).toBitmap()
    let gold=0
    for(let i=0;i<buf.length;i+=4)if(buf[i+2]>155&&buf[i+1]>120&&buf[i+2]-buf[i]>42)gold++
    if(gold<4600)continue
    const enabled=hotkey&&engine.ready&&loaded
    assert(enabled&&state.visibility==='visible'&&!engine.run)
    const report={state,hotkey,engineReady:engine.ready,enabled,automatedInput:false,seconds:(performance.now()-start)/1000}
    fs.writeFileSync(path.join(__dirname,'..','out','preflight.json'),JSON.stringify(report,null,2))
    console.log(JSON.stringify(report))
    return
  }
  throw Error('未在三分钟内加载到登录画面')
}
