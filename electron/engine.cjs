'use strict'
const fs=require('node:fs'),path=require('node:path')
const {spawn}=require('node:child_process')
const {Surface}=require('./surface.cjs')
const readline=require('node:readline')
const core=path.dirname(__dirname)
const out=path.join(core,'out')
const background=(process.env.ASURA_BACKGROUND??'1')==='1'
// 预览开关记录用户意愿。只在本来要编码或发送预览消息时看预览窗，不查询游戏窗口。
function previewUpdate(kind,ui){
  if(!ui||ui.isDestroyed())return false
  if(['active','returned','clear'].includes(kind))return true
  if(!['preview','pointer','clock'].includes(kind))return false
  return !background||(ui.isVisible()&&!ui.isMinimized())
}
const paintFailure='游戏画面连续 30 秒未能恢复刷新，已交还手动操作'
function paintExpired(r){
  return r.paint&&!r.matching&&performance.now()-r.paint.start>=30000
}
fs.mkdirSync(out,{recursive:true})
const python=process.env.ASURAZERO_PYTHON||path.join(core,'.venv','Scripts','python.exe')
const env={...process.env,PYTHONDONTWRITEBYTECODE:'1',PYTHONUTF8:'1',OPENCV_OPENCL_RUNTIME:'disabled'}
function dispose(child){
  if(!child||child.exitCode!==null)return
  // 先切断指令源，再给识别进程一点时间收尾。即使收尾慢也不会再次发出输入。
  if(child.stdin.writable)child.stdin.end('STOP\n')
  const t=setTimeout(()=>{if(child.exitCode===null)child.kill()},1800)
  t.unref()
}
class Engine {
  constructor({game,valid,emit,returned,offline=false,previewWindow}){
    Object.assign(this,{game,valid,emit,returned,offline})
    this.wc=game.webContents
    this.worker=null
    this.run=null
    this.ready=false
    this.closed=false
    this.preview=false
    this.previewWindow=previewWindow
    game.on('resize',()=>{if(this.run?.surface)this.run.surface.dirty=true})
  }
  prepare(){
    if(this.worker||this.closed)return
    const child=this.worker=spawn(python,['-B','-X','utf8','electron_worker.py'],
      {cwd:core,env,stdio:['pipe','pipe','pipe'],windowsHide:true})
    const fail=reason=>{
      if(this.worker!==child||this.closed)return
      if(this.run)this.stop(reason,true)
      else{
        this.worker=null
        this.ready=false
        dispose(child)
        this.emit('error',reason)
      }
    }
    child.once('error',()=>fail('无法启动识别进程，请检查 Python 环境'))
    child.once('exit',()=>fail('识别进程意外退出，请查看日志'))
    child.stdin.on('error',()=>fail('本地识别连接中断'))
    // 原有核心会在标准错误流输出运行信息，详细事件由核心自行写到 out。
    child.stderr.on('data',data=>{
      if(this.worker===child&&/Traceback|Error:/.test(data.toString()))
        fs.appendFileSync(path.join(out,'worker.log'),data)
    })
    const lines=readline.createInterface({input:child.stdout,crlfDelay:Infinity})
    lines.on('line',line=>{
      if(this.worker!==child)return
      try{
        const packet=JSON.parse(line)
        if(packet.op==='ready'){
          this.levels=packet.levels
          this.ready=true
          this.emit('ready',this.levels)
          return
        }
        if(!this.run){if(packet.op==='end')fail(packet.reason);return}
        this.handle(this.run,packet).catch(e=>{if(this.worker===child)fail(e.message)})
      }catch{fail('识别进程通信格式异常')}
    })
  }
  start(level,{games=1,record=false,randomMouse=true}={}){
    if(!Number.isInteger(games)||games<1||games>99||typeof record!=='boolean'||typeof randomMouse!=='boolean')return false
    if(this.closed||this.run||!this.ready||!this.levels.includes(level))return false
    if(!this.valid())return false
    const active=this.run={child:this.worker,settings:{level,games,record,randomMouse},start:performance.now(),down:false,preparing:true,
      position:null,frames:0,presses:0,verified:false,completed:false,events:[],last:Date.now()}
    this.ready=false
    active.originalSize=this.game.getContentSize()
    this.emit('active',level)
    this.hideWhenStable(active).catch(e=>{if(this.run===active)this.stop(e.message,true)})
    return true
  }
  async prepareWindow(active,folder=out){
    if(this.game.isMinimized()||this.game.isMaximized()||active.originalSize.join('x')!=='1152x720'){
      // Windows 最小化时可能报告 0×0。恢复真实客户区后再隐藏。
      if(this.game.isMinimized())this.game.restore()
      if(this.game.isMaximized())this.game.unmaximize()
      for(let i=0;i<6;i++){
        if(this.run!==active)return
        if(!this.game.isMinimized())this.game.setContentSize(1152,720)
        await new Promise(resolve=>setTimeout(resolve,90))
        if(this.run!==active)return
        if(!this.game.isMinimized()&&this.game.getContentSize().join('x')==='1152x720')break
      }
      if(this.run!==active)return
      if(this.game.isMinimized()||this.game.getContentSize().join('x')!=='1152x720')
        throw Error('游戏窗口恢复失败，尚未发送输入')
      const check=await Promise.race([this.wc.capturePage(),new Promise(resolve=>setTimeout(()=>resolve(null),650))])
      if(this.run!==active)return
      if(!check||check.isEmpty()||check.getSize().width!==1152||check.getSize().height!==720)
        throw Error('调整窗口后未能取得正确尺寸的画面，请在游戏显示时重试')
    }
    active.surface=new Surface(this,active,folder)
    // 在 Windows 隐藏窗口前维持页面焦点，避免先触发游戏的失焦暂停。
    await active.surface.prepareFocus()
    if(this.run!==active)return
    active.preparing=false
    this.game.setSkipTaskbar(true)
    this.game.hide()
    if(this.game.isVisible()){
      throw Error('窗口未能隐藏')
    }
    return true
  }
  async hideWhenStable(active){
    if(!await this.prepareWindow(active)||!this.guard(active))return
    active.watch=setInterval(()=>this.watch(active),300)
    active.surface.align().then(()=>{
      if(this.guard(active))active.child.stdin.write(JSON.stringify(active.settings)+'\n')
    }).catch(e=>{if(this.run===active)this.stop(e.message,true)})
    return true
  }
  watch(r){
    if(this.run!==r)return
    if(!r.verified&&performance.now()-r.start>6500)
      this.stop('未确认修罗牌桌，已恢复手动操作。请在牌桌出现后再开始。',true)
    else if(r.verified&&r.paint&&!r.matching){
      if(paintExpired(r))this.stop(paintFailure,true)
    }else if(Date.now()-r.last>5500)
      this.stop('截图或识别超时，已恢复手动操作',true)
  }
  guard(r){
    if(this.run!==r)return false
    if(!this.valid()||this.game.isVisible()||this.game.isFocused()||this.game.isMinimized()){
      this.stop('网页或窗口状态改变，已交还操作',true)
      return false
    }
    return true
  }
  // 子进程消息属于启动时的任务对象。先核对身份，再处理取图或按键，避免旧任务操作新牌桌。
  async handle(r,p){
    if(!this.guard(r))return
    r.last=Date.now()
    const {op}=p
    const input=r.child.stdin
    if(op==='end'){
      this.stop(p.reason,!p.success||!r.completed)
      return
    }
    if(op==='event'){
      if(p.kind==='log'&&p.value==='牌桌核验完成')r.verified=true
      if(p.kind==='completed')r.completed=p.value===r.settings.games
      if(this.offline)r.events.push([p.kind,p.value])
      this.emit(p.kind,p.value)
      // 识别等待由面板提示，后续帧仍可恢复。只有结束、接管或安全检查失败才撤销任务。
      return
    }
    if(op==='capture'){
      // 只对已核验过牌桌、没有按键在途的等待取图允许退回重读。
      const waiting=r.verified&&!r.down&&p.waiting===true
      r.matching=waiting&&p.matching===true
      // 等待取图仍按原协议返回 RETRY_FRAME，匹配期限由识别端计算。
      // 主动复核仅在双帧失败后重取，绝不重新执行 move、down 或 up。
      let img
      for(;;){
        if(paintExpired(r))throw Error(paintFailure)
        img=waiting?await r.surface.waitImage('frame',()=>r.surface.capture(true),3200)
                   :await r.surface.capture(false)
        if(!this.guard(r))return
        if(paintExpired(r))throw Error(paintFailure)
        if(img||waiting||!r.paint)break
        await new Promise(resolve=>setTimeout(resolve,80))
      }
      if(waiting&&!img){
        input.write('RETRY_FRAME\n')
        return
      }
      const {width,height}=img.getSize()
      if(width!==1152||height!==720||img.isEmpty())throw Error('截图尺寸异常')
      const buf=img.toBitmap()
      if(buf.length!==1152*720*4)throw Error('截图格式异常')
      if(r.paint){
        // 必须是本次实际交给识别端的新图，迟到的后台截图不能结束恢复。
        if(paintExpired(r))throw Error(paintFailure)
        r.surface.log('paint_recovered',{stage:r.paint.stage,durationMs:Math.round(performance.now()-r.paint.start)})
        r.paint=null
        r.last=Date.now()
        this.emit('log','画面已恢复，正在重新识别。')
      }
      r.frames++
      input.write('BGRA\n')
      input.write(buf)
      if(this.preview&&r.verified&&Date.now()-(r.previewAt||0)>100&&
         previewUpdate('preview',this.previewWindow)){
        r.previewAt=Date.now()
        this.emit('preview',img.resize({width:768,height:480,quality:'good'}).toJPEG(82).toString('base64'))
      }
      return
    }
    if(!r.verified)throw Error('牌桌尚未确认，已取消输入')
    if(op==='move'){
      if(!Number.isInteger(p.x)||!Number.isInteger(p.y)||p.x<0||p.x>=1152||p.y<9||p.y>=711||r.down)
        throw Error('鼠标位置异常')
      await r.surface.move({x:p.x,y:p.y})
    }else if(op==='down'||op==='up'){
      const sent=await r.surface.button(op==='down',op==='down'&&p.settlement===true,p.stage)
      if(sent===false){
        if(this.guard(r))input.write('RECHECK\n')
        return
      }
    }else throw Error('未知操作')
    if(this.guard(r))input.write('OK\n')
  }
  stop(reason,problem=false){
    const r=this.run
    if(!r)return
    // 优先撤销本轮权限。包括已经发出但尚未返回的 capturePage。
    this.run=null
    this.worker=null
    clearInterval(r.watch)
    if(r.down&&!this.wc.isDestroyed()){
      try{
        this.wc.sendInputEvent({type:'mouseMove',x:-25,y:-25})
        this.wc.sendInputEvent({type:'mouseUp',x:-25,y:-25,button:'left',clickCount:1})
      }catch{}
    }
    try{r.surface?.release(reason)}catch{}
    dispose(r.child)
    if(!this.closed)this.returned(reason,problem,r)
  }
  close(){
    this.closed=true
    if(this.run)this.stop('退出')
    if(this.worker)dispose(this.worker)
    this.worker=null
  }
}
module.exports={Engine,core,out,python,env,previewUpdate}
