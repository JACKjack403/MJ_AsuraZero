'use strict'

// 只允许首次加载的官方主框架请求一次填写。页面没有 Node 或 IPC 权限。
function setupLogin({game,ipcMain,entry,send,available}){
  const wc=game.webContents
  let phase='idle',timer,reply,navigated=false,loaded=false
  // 完成、取消或超时都要收回本次预填状态，防止迟到的页面消息作用于下一次登录。
  function finish(ok=false){
    if(phase==='done')return
    const waiting=phase!=='idle'
    phase='done'
    clearTimeout(timer)
    if(waiting&&!wc.isDestroyed())wc.send('login-cancel')
    reply?.(null)
    reply=null
    if(waiting)send('filled',ok)
  }
  function valid(){
    return available()&&game.isVisible()&&game.isFocused()&&!game.isMinimized()&&
      wc.getURL()===entry&&game.getContentSize().join('x')==='1152x720'
  }
  function begin(){
    if(phase!=='loading'||!loaded)return
    if(!valid())return finish()
    phase='checking'
    wc.send('login-start')
  }
  wc.on('did-finish-load',()=>{loaded=true;begin()})
  wc.on('did-start-navigation',(_e,url,same,main)=>{
    if(!main)return
    if(navigated||same||url!==entry)finish()
    navigated=true
  })
  wc.on('render-process-gone',()=>finish())
  game.on('blur',()=>finish())
  wc.on('before-input-event',(_e,input)=>{if(input.type==='keyDown')finish()})
  const trusted=e=>e.sender===wc&&e.senderFrame===wc.mainFrame
  ipcMain.on('login-end',(e,ok)=>{
    if(trusted(e))finish(phase==='password'&&ok===true&&valid())
  })
  ipcMain.handle('login-probe',async e=>{
    if(!trusted(e)||phase!=='checking'||!valid())return null
    phase='capture'
    try{
      const img=await wc.capturePage({x:710,y:130,width:390,height:330})
      if(phase!=='capture'||!valid()||img.isEmpty())return null
      phase='waiting'
      return new Promise(resolve=>{
        reply=resolve
        send('loginProbe',img.toPNG().toString('base64'))
      })
    }catch{return null}
  })
  ipcMain.handle('login-click',(e,secret)=>{
    if(!trusted(e)||!valid()||phase!==(secret?'email':'matched'))return false
    phase=secret?'password':'email'
    const point={x:830,y:secret?291:222}
    wc.sendInputEvent({type:'mouseMove',...point})
    for(const type of ['mouseDown','mouseUp'])
      wc.sendInputEvent({type,...point,button:'left',clickCount:1})
    return true
  })
  function command(cmd){
    if(cmd.action==='waitLogin'){
      if(phase!=='idle')return send('filled',false)
      phase='loading'
      timer=setTimeout(()=>finish(),75000)
      begin()
    }else if(cmd.action==='cancelFill')finish()
    else if(phase==='waiting'&&reply){
      if(!valid())return finish()
      if(cmd.action==='retryFill'){
        phase='checking'
        reply(false)
      }else if(cmd.action==='fill'){
        phase='matched'
        reply({email:cmd.email,password:cmd.password})
      }else return
      reply=null
    }
  }
  return {command,finish}
}
module.exports={setupLogin}
