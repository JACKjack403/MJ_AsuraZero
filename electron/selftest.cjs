'use strict'
const fs=require('node:fs'),path=require('node:path'),assert=require('node:assert/strict')
const {execFileSync}=require('node:child_process')
const {env,core,python}=require('./engine.cjs')
const wait=ms=>new Promise(r=>setTimeout(r,ms))
async function until(test,timeout=12000){
  const start=Date.now()
  while(!test()){
    if(Date.now()-start>timeout)throw Error('超时 '+test)
    await wait(10)
  }
}
module.exports=async function({engine,game,wc,ui,show,takeover,returned,activate,begin,monitor}){
  const output=path.join(core,'out','electron')
  fs.mkdirSync(output,{recursive:true})
  const dir=path.join(output,'fixtures')
  const report={electron:process.versions.electron,results:[],passed:false}
  const save=()=>fs.writeFileSync(path.join(output,'selftest.json'),JSON.stringify(report,null,2))
  save()
  execFileSync(python,['-B','fixtures_trial.py'],{cwd:core,env,windowsHide:true})
  let final
  engine.returned=(reason,problem,r)=>{
    returned(reason,problem,r)
    final={reason,problem,events:r.events,frames:r.frames,presses:r.presses,verified:r.verified,
      completed:r.completed,receipts:r.receipts,durationMs:Math.round(performance.now()-r.start)}
  }
  const uiEval=s=>ui.webContents.executeJavaScript(s)
  const pageEval=s=>wc.executeJavaScript(s)
  const start=async (name,source='key')=>{
    final=null
    engine.prepare()
    await wc.loadFile(path.join(dir,name+'.html'))
    if(name==='normal')game.setContentSize(1333,707)
    activate()
    show()
    await until(()=>engine.ready)
    if(source==='minimized'){
      game.minimize()
      await until(()=>game.isMinimized())
      await wait(240)
    }
    await pageEval('(async()=>{await Promise.all([...document.images].map(i=>i.decode()));window.start=performance.now();window.actions=[];return true})()')
    if(name==='reroute'){
      // 模拟页遮挡第一个悬停牌位，随机路径经过邻牌时会遮错。只在此例直达目标。
      await pageEval('window.failedX=null')
      assert(begin({level:'魂天',randomMouse:false}))
    }else if(source==='key'){
      wc.sendInputEvent({type:'keyDown',keyCode:'F8'})
      wc.sendInputEvent({type:'keyUp',keyCode:'F8'})
    }else assert(begin())
    await until(()=>(engine.run&&!engine.run.preparing&&!game.isVisible())||final)
    assert(!game.isVisible(),'窗口尚未隐藏')
  }
  async function finish(name){
    await until(()=>final)
    assert(game.isVisible())
    const data=await pageEval('({actions,hovered:window.hovered,clickMs:window.clickedAt-window.start})')
    report.results.push({name,...final,...data})
    console.log(name,final.reason,final.presses,JSON.stringify(data))
    save()
    return data
  }
  async function awaitReminder(){
    await until(()=>final||engine.run?.events.some(([kind])=>kind==='attention'))
    assert(!final&&engine.run&&!game.isVisible(),'等待提示不应终止隐藏任务')
    await wait(600)
    assert.equal(engine.run.events.filter(([kind])=>kind==='attention').length,1)
  }
  await until(()=>engine.ready)
  await wait(100)
  monitor(true)
  await until(()=>engine.preview)
  ui.showInactive()
  for(const name of ['exchange','retry','unanswered','delayed','normal','urgent','missing','rendered','title-loss','reroute']){
    await start(name,name==='normal'?'panel':name==='urgent'?'minimized':'key')
    if(name==='exchange'){
      await until(()=>engine.run?.presses>=1||final)
      await wait(90)
      assert(!game.isVisible())
      assert(await uiEval("document.getElementById('board').naturalWidth===768 && document.getElementById('cursor').getAttribute('visibility')==='visible'"))
      const image=await Promise.race([ui.webContents.capturePage(),wait(1200)])
      assert(image&&!image.isEmpty(),'预览未更新')
      fs.writeFileSync(path.join(output,'panel-preview.png'),image.toPNG())
      const [b,g,r]=image.toBitmap().subarray((Math.round(image.getSize().height/2)*image.getSize().width+630)*4)
      assert(g>b&&g>r,'预览未绘制模拟牌桌')
      ui.hide()
    }
    if(name==='unanswered'){
      await awaitReminder()
      assert.equal(engine.run.presses,5)
      takeover()
    }
    const data=await finish(name)
    if(name==='exchange'){
      assert(await uiEval("!document.getElementById('board').hasAttribute('src')"))
      monitor(false)
      await until(()=>!engine.preview)
    }
    if(name!=='unanswered')assert(!final.problem&&final.completed&&final.verified,JSON.stringify(final))
    const inputs=final.receipts.filter(r=>r.event==='input')
    assert.deepEqual(final.receipts.find(r=>r.event==='geometry').content,[1152,720])
    assert(inputs.every(r=>r.hoverPaintMs>=0&&r.heldPaintMs>=0))
    assert.equal(inputs.length,data.actions.length)
    assert(inputs.every(r=>r.down&&r.up&&r.click&&r.hoverMatches&&r.events.every(e=>e.focus&&e.trusted)))
    if(name==='rendered')assert(inputs[0].events.every(e=>e.tag==='CANVAS'))
    if(name==='title-loss')assert(await pageEval("cover.style.display==='block'"))
    if(name==='reroute'){
      const failed=await pageEval('window.failedX')
      assert(Number.isFinite(failed)&&Math.abs(failed-data.actions[0][0])>30)
      assert(final.events.some(([k,v])=>k==='log'&&v.includes('备选牌')))
    }
    if(['exchange','retry','unanswered','delayed'].includes(name)){
      const targets=JSON.parse(fs.readFileSync(path.join(dir,'expected.json')))
      if(name==='retry'||name==='unanswered')targets.push(targets.at(-1))
      assert.equal(data.actions.length,targets.length)
      assert(data.actions.every(([x,y],i)=>Math.abs(x-targets[i][0])<=7&&Math.abs(y-targets[i][1])<=7))
      const confirmed=final.events.filter(([k,v])=>k==='log'&&v.includes('换牌已确认'))
      assert.equal(confirmed.length,name==='unanswered'?0:1)
      if(name==='unanswered')assert(!final.problem&&!final.completed)
      else assert(final.events.some(([k,v])=>k==='log'&&v.includes('识别到换牌等待画面')))
      assert(final.events.some(([k,v])=>k==='clock'&&v[0]==='exchange'&&v[1]===5&&v[2]===20&&!v[3]))
    }else{
      assert.equal(data.actions.filter(([,y])=>y>600).length,1)
      assert(data.actions[0][1]>600)
      if(name==='missing'){
        assert(data.actions.length<=2)
        if(data.actions.length===2)assert.deepEqual(data.actions[1],[24,402])
      }else assert.equal(data.actions.length,1)
      assert(Math.abs(data.hovered-data.actions[0][0])<=12)
      assert.equal(final.events.filter(([k])=>k==='latency').length,1)
      if(name==='urgent')assert(final.events.some(([k,v])=>k==='clock'&&v[1]===1&&v[2]===20&&v[3]))
    }
  }
  await start('unread')
  await awaitReminder()
  assert.equal(engine.run.presses,0)
  await pageEval("clearInterval(pulseTimer);lamp.remove();obstruction.remove()")
  assert.equal((await finish('unread-pulse')).actions.length,1)
  assert(!final.problem&&final.completed&&final.events.some(([k])=>k==='recovered'))
  await start('blocked')
  await awaitReminder()
  assert.equal(engine.run.presses,2)
  assert(!engine.run.events.some(([k])=>k==='latency'))
  await pageEval('window.showRest()')
  const blocked=await finish('ignored-discard')
  assert(!final.problem&&final.completed&&final.events.some(([k])=>k==='recovered'))
  assert.equal(blocked.actions.length,2)
  assert(blocked.actions.every(([x,y])=>y>600&&Math.abs(x-blocked.actions[0][0])<=17))
  assert.equal(final.events.filter(([k])=>k==='latency').length,1)
  await start('normal')
  await until(()=>engine.run?.down||final)
  assert(engine.run?.down,'未在按下阶段截获')
  takeover()
  await wait(600)
  assert.equal((await finish('held-takeover')).actions.length,0)
  assert(!engine.run&&game.isVisible())
  await start('unknown')
  await wait(250)
  await uiEval('document.getElementById("manual").click()')
  await wait(500)
  assert.equal((await finish('panel-stop')).actions.length,0)
  await start('unknown')
  assert.equal((await finish('unknown')).actions.length,0)
  assert(final.problem&&!final.verified)
  report.passed=true
  save()
}
