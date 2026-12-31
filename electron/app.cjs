'use strict'
const {app,BrowserWindow,globalShortcut,ipcMain,shell,dialog}=require('electron')
const net=require('node:net')
const readline=require('node:readline')
const fs=require('node:fs'),path=require('node:path')
const {Engine,out,python,previewUpdate}=require('./engine.cjs')
const panelTest=process.argv.includes('--panel-test')
const offline=panelTest||process.argv.includes('--self-test')
const preview=!offline&&process.argv.includes('--preflight')
const base=path.join(__dirname,'state',panelTest?'panel-test':offline?'test':preview?'preflight':'live')
fs.mkdirSync(base,{recursive:true})
app.setPath('userData',base)
app.commandLine.appendSwitch('force-device-scale-factor','1')
const entry='https://game.maj-soul.com/1/'
const allowed=url=>/^https:\/\/game\.maj-soul\.(com|net)\/1\/?([?#].*)?$/.test(url)
let ui,game,engine,hotkey=false,closing=false,loaded=false
let panel,login,epoch=0,detached=false
function state(){
  send('state',{ready:!!(hotkey&&loaded&&engine?.ready),loaded,hotkey,epoch})
}
const send=(kind,value)=>{
  if(previewUpdate(kind,ui))
    ui.webContents.send('update',{kind,value})
  if(panel?.writable&&kind!=='pointer'&&kind!=='preview')
    panel.write(JSON.stringify([kind,value])+'\n')
  if(kind==='ready'||kind==='loaded')state()
}
function monitor(enabled){
  engine.preview=enabled
  if(enabled&&engine.run)ui.showInactive()
  else{ui.hide();send('clear')}
}
// 控制面板与主进程通过命令和事件两条管道通信。任意一端失联后都不能继续依赖原面板接管。
function connect(){
  const filename=process.env.ASURAZERO_PIPE
  if(!filename)throw Error('请从修罗助手面板打开 Electron')
  const timeout=setTimeout(()=>{if(!panel)quit()},12000)
  // Windows 的同步 ReadFile 和 WriteFile 不能在同一文件句柄上相互等待。
  const server=net.createServer(commands=>{
    server.close()
    const disconnect=()=>{
      if(detached||closing)return
      panel?.destroy()
      commands.destroy()
      panel=null
      detached=true
      takeover()
      globalShortcut.unregisterAll()
      engine.close()
      ui.hide()
      game.setTitle('雀魂 · 已交还手动操作，关闭此窗口后可重新连接')
    }
    commands.on('error',disconnect)
    commands.on('close',disconnect)
    const events=net.createServer(socket=>{
      events.close()
      clearTimeout(timeout)
      panel=socket
      socket.on('error',disconnect)
      socket.on('close',disconnect)
      state()
    })
    events.listen(filename+'-events')
    readline.createInterface({input:commands}).on('line',line=>{
      const cmd=JSON.parse(line)
      if(['waitLogin','retryFill','fill','cancelFill'].includes(cmd.action))login?.command(cmd)
      else if(cmd.action==='manual')takeover()
      else if(cmd.action==='close'){
        if(engine.run)takeover()
        else quit()
      }else if(cmd.action==='preview')monitor(cmd.enabled===true)
      else if(cmd.action==='start'){
        if(cmd.epoch!==epoch||!begin(cmd)){
          send('refused','启动条件已改变，请确认游戏已加载，重新开始。')
          state()
        }
      }
    })
  })
  server.listen(filename)
}
function fail(err){
  if(closing)return
  engine?.close()
  if(offline||preview){
    console.error(String(err.stack||err))
    app.exit(1)
  }else{
    show()
    dialog.showErrorBox('Electron 已停止',String(err.message||err))
    app.quit()
  }
}
function show(){
  if(!game||game.isDestroyed()||closing)return
  game.setSkipTaskbar(false)
  if(game.isMinimized())game.restore()
  if(offline)game.showInactive()
  else{game.show();game.focus();game.webContents.focus()}
}
function returned(reason,problem,r){
  show()
  ui.hide()
  epoch++
  send('returned',{reason,problem,presses:r.presses})
  if(problem&&!offline)shell.beep()
  if(panelTest&&!detached){
    // 本地面板联测每项从新牌桌开始。正式接管时必须保留现有页面。
    loaded=false
    game.webContents.loadFile(path.join(out,'electron','fixtures','series.html')).then(()=>{
      loaded=true
      engine.prepare()
      state()
    })
  }else if(!offline&&!detached)engine.prepare()
}
// 接管会使旧任务失效。异步返回的准备结果不能在用户取回窗口后再次隐藏它。
function takeover(){
  login?.finish()
  epoch++
  if(engine?.run)engine.stop('已停止自动操作，交还手动控制')
  else show()
  state()
}
function begin(settings={level:'魂天'}){
  login?.finish()
  if(detached||engine.run||(!hotkey&&!offline)||!loaded||!engine.ready)return false
  if(!engine.start(settings.level,settings))return false
  if(engine.preview)ui.showInactive()
  return true
}
function quit(){
  if(closing)return
  login?.finish()
  closing=true
  engine?.close()
  app.quit()
}
if(!app.requestSingleInstanceLock())app.quit()
else{
  app.on('second-instance',()=>{if(game&&!engine?.run)show()})
  app.on('will-quit',()=>globalShortcut.unregisterAll())
  app.on('before-quit',()=>{closing=true;engine?.close()})
  process.on('uncaughtException',fail)
  process.on('unhandledRejection',fail)
  app.whenReady().then(boot).catch(fail)
}
async function boot(){
  const prefs={nodeIntegration:false,contextIsolation:true,sandbox:true,devTools:false}
  game=new BrowserWindow({width:1152,height:720,useContentSize:true,show:false,resizable:false,
    backgroundColor:'#101623',title:'雀魂 · 登录后手动匹配修罗之战',autoHideMenuBar:true,
    webPreferences:{...prefs,partition:'asurazero',backgroundThrottling:false,
      preload:path.join(__dirname,'guard.cjs')}})
  game.setMenu(null)
  game.setContentSize(1152,720)
  const wc=game.webContents
  wc.setAudioMuted(true)
  wc.setWindowOpenHandler(()=>({action:'deny'}))
  wc.session.setPermissionCheckHandler(()=>false)
  wc.session.setPermissionRequestHandler((_wc,_p,cb)=>cb(false))
  wc.session.on('will-download',e=>e.preventDefault())
  if(offline)wc.session.webRequest.onBeforeRequest({urls:['http://*/*','https://*/*','ws://*/*','wss://*/*']},(_d,cb)=>cb({cancel:true}))
  wc.on('will-navigate',(e,url)=>{if(offline||!allowed(url))e.preventDefault()})
  wc.on('will-redirect',(e,url,_same,main)=>{if(main&&(offline||!allowed(url)))e.preventDefault()})
  wc.on('did-start-navigation',(_e,_url,inPlace,main)=>{
    if(main&&!inPlace){loaded=false;epoch++;state();if(engine?.run)engine.stop('页面重新加载，已交还控制',true)}
  })
  if(!offline)wc.on('did-finish-load',()=>{loaded=allowed(wc.getURL());send('loaded',loaded)})
  wc.on('render-process-gone',()=>{loaded=false;engine?.stop('游戏页面意外退出',true);send('error','游戏页面意外退出，请重新打开 Electron。')})
  wc.on('page-title-updated',e=>{
    e.preventDefault()
    if(!detached)game.setTitle('雀魂 · 入桌后按 F8 隐藏并开始    Ctrl + Alt + F9 手动接管')
  })
  game.on('show',()=>{
    if(engine?.run&&!engine.run.preparing)engine.stop('游戏窗口已显示，自动操作停止')
  })
  game.on('closed',quit)
  ui=new BrowserWindow({width:768,height:570,useContentSize:true,minWidth:570,minHeight:405,
    show:false,title:'修罗助手 · 牌桌预览',backgroundColor:'#101725',autoHideMenuBar:true,
    webPreferences:{...prefs,preload:path.join(__dirname,'ui-bridge.cjs')}})
  ui.setMenu(null)
  // 最小化后不再推送预览。清掉旧图、鼠标轨迹与读秒，恢复时只展示新消息。
  if((process.env.ASURA_BACKGROUND??'1')==='1'){
    ui.on('minimize',()=>{if(!ui.isDestroyed())ui.webContents.send('update',{kind:'clear'})})
  }
  // Windows 有时会保留 D3D 子窗挂接前的位置。只在预览显示或改变尺寸后检查。
  if(process.platform==='win32'){
    let timer
    const schedule=()=>{
      clearTimeout(timer)
      timer=setTimeout(()=>{
        if(closing||ui.isDestroyed()||!ui.isVisible()||ui.isMinimized())return
        try{
          const gpu=app.getAppMetrics().find(p=>p.type==='GPU')
          if(!gpu)return
          const hwnd=ui.getNativeWindowHandle().readUInt32LE()
          require('node:child_process').execFile(python,
            ['-B','-X','utf8',path.join(__dirname,'preview_surface.py'),String(hwnd),String(process.pid),String(gpu.pid)],
            {windowsHide:true,timeout:3500},(err,stdout)=>{
              if(err)console.warn('预览窗口校正未完成',err.code)
              else if(stdout.trim())console.log('预览窗口',stdout.trim())
            })
        }catch{console.warn('预览窗口检查不可用')}
      },180)
    }
    for(const event of ['show','restore','resized','maximize','unmaximize'])ui.on(event,schedule)
    ui.on('hide',()=>clearTimeout(timer))
  }
  ui.webContents.setWindowOpenHandler(()=>({action:'deny'}))
  ui.webContents.on('will-navigate',e=>e.preventDefault())
  ui.on('close',e=>{
    if(!closing){e.preventDefault();monitor(false);send('previewClosed',true)}
  })
  engine=new Engine({game,offline,returned,emit:send,previewWindow:ui,valid:()=>{
    if(!loaded||game.isDestroyed()||wc.isDestroyed()||wc.isCrashed())return false
    return offline?wc.getURL().startsWith('file:///'):allowed(wc.getURL())
  }})
  ipcMain.on('command',(e,command)=>{
    if(e.sender!==ui.webContents||e.senderFrame!==ui.webContents.mainFrame)return
    if(command==='manual')takeover()
  })
  wc.on('before-input-event',(e,input)=>{
    if(input.key==='F8'&&!detached){
      e.preventDefault()
      if(input.type==='keyDown'&&!input.isAutoRepeat&&!engine.run&&(offline||game.isFocused())){
        if(offline&&!panelTest)begin()
        else send('requestStart',epoch)
      }
    }
  })
  await ui.loadFile('panel.html')
  if(!offline){
    hotkey=globalShortcut.register('Control+Alt+F9',takeover)
    globalShortcut.register('Control+Alt+F12',()=>{if(engine.run)takeover()})
    if(!preview){
      login=require('./login.cjs').setupLogin({game,ipcMain,entry,send,
        available:()=>loaded&&!closing&&!detached&&!engine.run})
      connect()
    }
  }
  engine.prepare()
  if(panelTest){
    hotkey=true
    await wc.loadFile(path.join(out,'electron','fixtures','series.html'))
    loaded=true
    connect()
    return
  }
  if(offline){
    await require('./selftest.cjs')({engine,game,wc,ui,show,takeover,begin,returned,monitor,
      activate:()=>{loaded=true;send('loaded',true)}})
    engine.close()
    app.exit(0)
    return
  }
  if(!preview)show()
  try{await wc.loadURL(entry)}
  catch(err){
    if(closing)return
    if(preview)throw err
    login?.finish()
    send('error','官网加载失败，请检查网络后重新打开 Electron。')
    return
  }
  loaded=allowed(wc.getURL())
  send('loaded',loaded)
  if(preview){
    try{
      await require('./preflight.cjs')({game,ui,engine,hotkey,loaded})
    }finally{engine.close()}
    app.exit(0)
  }
}
