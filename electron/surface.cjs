'use strict'
const {ipcMain,nativeImage}=require('electron')
const fs=require('node:fs'),path=require('node:path')
const width=1152,height=720
const sleep=ms=>new Promise(resolve=>setTimeout(resolve,ms))
const geometry=`[innerWidth,innerHeight,devicePixelRatio,visualViewport.scale,
  visualViewport.width,visualViewport.height,scrollX,scrollY,document.hasFocus(),document.visibilityState]`
function exact(v){
  return v[0]===width&&v[1]===height&&v[2]===1&&v[3]===1&&
    v[4]===width&&v[5]===height&&!v[6]&&!v[7]&&v[8]&&v[9]==='visible'
}
class Surface{
  constructor(engine,run,out){
    this.engine=engine
    this.run=run
    this.wc=engine.wc
    this.win=engine.game
    this.cdp=this.wc.debugger
    this.id=Date.now()
    this.file=path.join(out,'electron.jsonl')
    this.ack=[]
    this.observe=(event,data)=>{
      if(event.sender!==this.wc||event.senderFrame!==this.wc.mainFrame||data.id!==this.id)return
      this.ack.push(data)
      if(this.ack.length>12)this.ack.shift()
    }
    ipcMain.on('trial-input',this.observe)
  }
  log(event,data={}){
    const row={run:this.id,ms:Date.now()-this.id,event,...data}
    fs.appendFile(this.file,JSON.stringify(row)+'\n',()=>{})
    if(this.engine.offline)(this.run.receipts??=[]).push(row)
  }
  check(){
    if(!this.engine.guard(this.run))throw Error('已接管')
  }
  async command(method,params={}){
    this.check()
    const start=performance.now()
    const result=await this.cdp.sendCommand(method,params)
    this.check()
    const ms=Math.round(performance.now()-start)
    if(ms>=150)this.log('slow_command',{method,type:params.type,durationMs:ms})
    return result
  }
  async measure(){
    this.check()
    const v=await this.wc.executeJavaScriptInIsolatedWorld(1005,[{code:geometry}])
    this.check()
    return v
  }
  async prepareFocus(){
    if(this.engine.run!==this.run||this.win.isMinimized())throw Error('游戏仍处于最小化状态')
    if(!this.attached){
      this.cdp.attach('1.3')
      this.attached=true
    }
    await this.cdp.sendCommand('Emulation.setFocusEmulationEnabled',{enabled:true})
  }
  async align(){
    this.check()
    const before=this.lastSize?this.win.getContentSize():this.run.originalSize
    this.wc.setZoomFactor(1)
    if(this.win.getContentSize().join('x')!=='1152x720')this.win.setContentSize(width,height)
    if(!this.attached)await this.prepareFocus()
    // 固定游戏 CSS 视口。截图坐标和输入始终使用同一套 CSS 像素。
    const actual=await this.measure()
    if(actual[0]!==width||actual[1]!==height||actual[2]!==1)
      await this.command('Emulation.setDeviceMetricsOverride',{width,height,deviceScaleFactor:1,mobile:false})
    if(!this.style){
      const key=await this.wc.insertCSS('html,body{overflow:hidden!important}',{cssOrigin:'user'})
      if(this.engine.run!==this.run){
        await this.wc.removeInsertedCSS(key)
        this.check()
      }
      this.style=key
    }
    this.wc.send('trial-arm',this.id)
    let viewport
    for(const delay of [35,65,110,180]){
      await sleep(delay)
      viewport=await this.measure()
      if(exact(viewport))break
    }
    this.log('geometry',{before,content:this.win.getContentSize(),viewport})
    if(!exact(viewport)||this.win.getContentSize().join('x')!=='1152x720')
      throw Error('无法校准游戏窗口、视口或页面焦点，已取消输入')
    this.run.position=null
    this.moved=false
    this.lastSize=this.win.getContentSize().join('x')
    this.lastFrame=0
    this.dirty=false
    if(before[0]!==width||before[1]!==height)
      this.engine.emit('log','已将游戏视口从 '+before.join(' × ')+' 校准为 1152 × 720')
  }
  async nextPaint(stage){
    // 渲染线程卡住时，页内计时器也可能不走。主进程限时，迟到回调不得放行。
    const start=performance.now()
    // 不释放悬挂请求的占位，防止迟到回调清除新请求。最多两次在途。
    const key=this.busy?.has('paint')?'paint2':'paint'
    const busy=this.busy?.has(key)
    const delay=await this.waitImage(key,()=>this.wc.executeJavaScriptInIsolatedWorld(1005,[{code:`new Promise(resolve=>{
      const t=performance.now()
      const timer=setTimeout(()=>resolve(-1),280)
      requestAnimationFrame(()=>requestAnimationFrame(()=>{
        clearTimeout(timer)
        resolve(Math.round(performance.now()-t))
      }))
    })`}]),280)
    this.check()
    const result=busy?'busy':delay===null?'timeout':delay<0?'slow':'ok'
    if(stage==='retry')this.log('paint_probe',{key,result})
    if(delay===null||delay<0){
      this.lastFrame=0
      if(!this.run.paint){
        this.run.paint={start,stage}
        this.log('paint_timeout',{stage,key,result})
        this.engine.emit('log','画面刷新延迟，等待新画面重新识别。')
      }
      // down 已送达时让原流程及时松开一次。只有取图可以重试，绝不重发输入。
      return -1
    }
    return delay
  }
  async changedFrame(){
    // 仅在双帧重试仍失败时独立取图。两张同源新图共用 280ms，不使用失效前的截图。
    const start=performance.now()
    const finish=(result,img=null)=>{
      this.log('paint_sample',{result,durationMs:Math.round(performance.now()-start)})
      return img
    }
    let first
    for(let i=0;i<2;i++){
      if(i)await sleep(80)
      this.check()
      const remaining=280-(performance.now()-start)
      if(this.dirty||this.run.down)return finish('cancelled')
      if(remaining<=0)return finish('timeout')
      if(this.busy?.has('paintSample'))return finish('busy')
      const img=await this.waitImage('paintSample',()=>this.wc.capturePage().catch(()=>null),remaining)
      this.check()
      if(this.dirty||this.run.down)return finish('cancelled')
      if(!img||img.isEmpty())return finish('unavailable')
      const size=img.getSize()
      if(size.width!==width||size.height!==height)return finish('size')
      const buf=img.toBitmap()
      if(buf.length!==width*height*4)return finish('format')
      // 稀疏比较 RGB，排除黑屏、透明度变化和少数像素噪声。
      let lit=0,changed=0
      for(let p=0;p<buf.length;p+=4*17){
        if(Math.max(buf[p],buf[p+1],buf[p+2])>16)lit++
        if(first&&Math.max(Math.abs(first[p]-buf[p]),Math.abs(first[p+1]-buf[p+1]),
                           Math.abs(first[p+2]-buf[p+2]))>=12)changed++
      }
      if(performance.now()-start>=280)return finish('timeout')
      if(lit<64)return finish('black')
      if(!first){first=buf;continue}
      if(changed<32)return finish('unchanged')
      this.lastFrame=performance.now()
      this.frameMs=Math.round(this.lastFrame-start)
      return finish('changed',img)
    }
  }
  // 为每种取图请求保留独立的在途标记。等待超时只结束本次等待，底层请求仍可能稍后返回。
  async waitImage(key,read,ms){
    // 超时的图永远不回填。每个取图通道最多留一个未返回的请求。
    const busy=this.busy??=new Set()
    if(busy.has(key))return null
    busy.add(key)
    let timer
    const result=Promise.resolve().then(read).finally(()=>busy.delete(key))
    try{
      return await Promise.race([result,new Promise(resolve=>{timer=setTimeout(()=>resolve(null),ms)})])
    }finally{clearTimeout(timer)}
  }
  async waitingShot(key,read,ms){
    if(this.busy?.has(key))return {result:'busy'}
    const start=performance.now()
    let rejected=false,late=false
    const img=await this.waitImage(key,()=>read().catch(()=>{
      rejected=true
      return null
    }).finally(()=>{
      if(late)this.log('capture_late',{key,durationMs:Math.round(performance.now()-start)})
    }),ms)
    late=this.busy.has(key)
    return {img,result:late?'timeout':rejected?'rejected':img?'ok':'empty'}
  }
  async waitProbe(){
    // 三个旧请求都还在途。仅失败后冷却，成功后逐帧新取，不阻塞原轮询频率。
    const start=performance.now()
    this.lastFrame=0
    if(start<this.probeAfter)return null
    const {img,result}=await this.waitingShot('waitProbe',()=>this.wc.capturePage(),350)
    this.check()
    const failed=reason=>{
      this.probeAfter=performance.now()+350
      this.log('capture_probe',{result:reason,durationMs:Math.round(performance.now()-start)})
      return null
    }
    if(!img)return failed(result)
    const r=this.run
    if(!r.verified||r.down||r.matching||r.paint||this.moved||this.dirty||
        this.win.getContentSize().join('x')!=='1152x720')return failed('cancelled')
    const size=img.getSize()
    if(img.isEmpty()||size.width!==width||size.height!==height)return failed('size')
    const buf=img.toBitmap()
    if(buf.length!==width*height*4)return failed('format')
    let lit=0
    for(let p=0;p<buf.length&&lit<64;p+=4*17){
      if(Math.max(buf[p],buf[p+1],buf[p+2])>16)lit++
    }
    if(lit<64)return failed('black')
    const now=performance.now()
    if(now-start>=350)return failed('late')
    this.lastFrame=now
    this.frameMs=Math.round(now-start)
    this.log('capture',{via:'waitProbe',durationMs:this.frameMs})
    return img
  }
  // 鼠标移动后先等待页面重绘。取图失败可以等新帧，已经送达的输入则不能随着取图重试再发一次。
  async capture(waiting=false){
    this.check()
    if(this.dirty||this.win.getContentSize().join('x')!==this.lastSize)await this.align()
    if(this.moved||this.run?.paint){
      this.moved=false
      const retry=!!this.run.paint
      this.hoverMs=await this.nextPaint(retry?'retry':'move')
      if(this.hoverMs<0){
        if(!retry||!this.run.verified||this.run.down)return null
        return this.changedFrame()
      }
      if(this.run.paint)waiting=true
    }
    if(waiting&&this.run?.verified&&!this.run.down&&!this.run.matching&&!this.run.paint&&
       this.busy?.has(0)&&this.busy.has(1)&&this.busy.has('protocol'))return this.waitProbe()
    for(let i=0;i<3;i++){
      let img,result
      const started=performance.now()
      if(i<2){
        if(waiting){
          ({img,result}=await this.waitingShot(i,()=>this.wc.capturePage(),350))
        }else{
          let timeout
          try{
            img=await Promise.race([this.wc.capturePage().catch(()=>null),
              new Promise(resolve=>{timeout=setTimeout(()=>resolve(null),350)})])
          }finally{clearTimeout(timeout)}
        }
        this.check()
        if(!img){this.log('capture_timeout',{attempt:i+1,result});continue}
      }else{
        const capture=()=>this.command('Page.captureScreenshot',{format:'png',fromSurface:true,captureBeyondViewport:false})
        const shot=waiting?await this.waitingShot('protocol',capture,1500):{img:await capture()}
        this.check()
        if(!shot.img&&waiting){
          this.log('capture_retry',{stage:'waiting',result:shot.result})
          this.probeAfter=performance.now()+350
          this.lastFrame=0
          return null
        }
        img=nativeImage.createFromBuffer(Buffer.from(shot.img.data,'base64'))
      }
      const size=img.getSize()
      if(!img.isEmpty()&&size.width===width&&size.height===height&&!this.dirty){
        this.lastFrame=performance.now()
        this.frameMs=Math.round(this.lastFrame-started)
        if(i===2||this.frameMs>=150)this.log('capture',{via:i===2?'protocol':'electron',durationMs:this.frameMs})
        return img
      }
      this.log('bad_frame',{size,attempt:i+1})
      if(i<2)await this.align()
    }
    throw Error('截图尺寸复核失败，已停止本次操作')
  }
  async move(position){
    this.check()
    if(this.dirty)throw Error('鼠标移动期间窗口变化，已取消输入')
    const start=performance.now()
    // 隐藏的官网画布上，逐点等待协议的 mouseMoved 曾耗时近一秒。
    // 移动沿用 Electron 页面输入。按键仍独立核验并等待回执。
    this.wc.sendInputEvent({type:'mouseMove',...position})
    this.moveMs=Math.round(performance.now()-start)
    this.run.position=position
    this.moved=true
    if(this.engine.preview)this.engine.emit('pointer',position)
  }
  async button(down,settlement=false,stage){
    this.check()
    const start=performance.now()
    const r=this.run,p=r.position
    if(!p||r.down===down)throw Error('鼠标按键或坐标已失效')
    if(down){
      const viewport=await this.measure()
      const content=this.win.getContentSize()
      const age=this.lastFrame?performance.now()-this.lastFrame:Infinity
      const reasons=[]
      if(!exact(viewport))reasons.push('viewport')
      if(this.dirty||content.join('x')!==this.lastSize)reasons.push('resize')
      if(this.moved)reasons.push('move')
      if(r.paint)reasons.push('paint')
      if(age>950)reasons.push('stale')
      if(reasons.length){
        // 只撤回尚未发送的按下。换牌、续局弹窗和奖励翻页只允许单一帧过期。
        const staleOnly=!!this.lastFrame&&reasons.length===1&&reasons[0]==='stale'
        const retry=(settlement&&exact(viewport))||(staleOnly&&['exchange','rematch','reward'].includes(stage))
        this.log('blocked_input',{viewport,position:p,content,ageMs:Math.round(age),reasons,retry,stage})
        if(retry){
          this.lastFrame=0
          return false
        }
        throw Error('点击前视口或画面已失效，取消本次操作')
      }
      this.ack=[]
      r.down=true
    }
    const type=down?'mousePressed':'mouseReleased'
    await this.command('Input.dispatchMouseEvent',{type,...p,button:'left',buttons:down?1:0,clickCount:1})
    if(!down)r.down=false
    const received=name=>this.ack.some(a=>a.type===name&&a.x===p.x&&a.y===p.y&&a.trusted)
    for(let i=0;i<10&&!received(down?'mousedown':'click');i++){
      await sleep(8)
      this.check()
    }
    const ok=received(down?'mousedown':'mouseup')&&this.ack.every(a=>a.focus)
    const duration=Math.round(performance.now()-start)
    if(down)this.downMs=duration
    if(ok&&down)this.heldPaintMs=await this.nextPaint('down')
    if(!down||!ok)this.log('input',{...p,events:this.ack.slice(),down:received('mousedown'),up:received('mouseup'),click:received('click'),
      hoverMatches:this.ack.some(a=>a.type==='mousedown'&&a.hoverX===p.x&&a.hoverY===p.y),
      moveMs:this.moveMs,frameMs:this.frameMs,downMs:this.downMs,upMs:down?null:duration,
      hoverPaintMs:this.hoverMs,heldPaintMs:this.heldPaintMs})
    if(!ok)throw Error('未核实页面焦点和鼠标'+(down?'按下':'松开')+'事件，已取消后续操作')
    if(!down&&!received('click'))this.engine.emit('log','页面收到按下与松开，未收到点击事件，正在核对画面')
    if(!down){
      r.presses++
      await this.nextPaint('up')
    }
    if(this.engine.preview)this.engine.emit('pointer',{...p,down})
  }
  release(reason){
    this.log('stop',{reason,frames:this.run.frames,presses:this.run.presses})
    ipcMain.removeListener('trial-input',this.observe)
    if(this.wc.isDestroyed())return
    this.wc.send('trial-arm',0)
    if(this.style)this.wc.removeInsertedCSS(this.style).catch(()=>{})
    // 销毁本次独占协议会话，同时释放焦点模拟和视口覆盖。
    if(this.attached&&this.cdp.isAttached())this.cdp.detach()
  }
}
module.exports={Surface}
