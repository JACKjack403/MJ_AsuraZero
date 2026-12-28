// 隐藏任务期间只回报可信鼠标事件。登录预填在任务开始前单独执行。
const {ipcRenderer}=require('electron')
let run=0
let hoverX,hoverY
ipcRenderer.on('trial-arm',(_e,id)=>{run=id;hoverX=hoverY=undefined})
window.addEventListener('mousemove',e=>{
  if(run&&e.isTrusted){hoverX=e.clientX;hoverY=e.clientY}
},true)
for(const type of ['mousedown','mouseup','click']){
  window.addEventListener(type,e=>{
    if(!run||!e.isTrusted||e.clientX<0||e.clientY<0)return
    ipcRenderer.send('trial-input',{id:run,type,x:e.clientX,y:e.clientY,tag:e.target.tagName,
      trusted:e.isTrusted,focus:document.hasFocus(),hoverX,hoverY})
  },true)
}
// 接管时在视口外取消拖住的左键，不把这次释放转成页面点击。
window.addEventListener('click',e=>{
  if(e.clientX===-25&&e.clientY===-25){
    e.preventDefault()
    e.stopImmediatePropagation()
  }
},true)

// 在隔离上下文检查 Unity 临时挂载的原生输入框。凭据只经 IPC 传值，
// 不拼入脚本、命令行、剪贴板或日志。任一项检查失败即交还手动登录。
ipcRenderer.once('login-start',async ()=>{
  const wait=ms=>new Promise(resolve=>setTimeout(resolve,ms))
  let cancelled=false,expectedY=0,ok=false
  const cancel=()=>{cancelled=true}
  const pointer=e=>{
    if(!e.isTrusted)return
    if(!expectedY||e.clientX!==830||e.clientY!==expectedY)cancel()
    expectedY=0
  }
  const safe=()=>!cancelled&&!run&&window===top&&document.hasFocus()&&
    location.href==='https://game.maj-soul.com/1/'&&innerWidth===1152&&innerHeight===720&&
    !scrollX&&!scrollY&&visualViewport.scale===1
  const empty=()=>!document.querySelector('input:focus, textarea:focus')
  function canvasReady(){
    const nodes=document.querySelectorAll('canvas#unity-canvas')
    if(nodes.length!==1)return false
    const r=nodes[0].getBoundingClientRect()
    return r.x===0&&r.y===36&&r.width===1152&&r.height===648
  }
  // 登录表单可能在等待期间被用户修改。凭据只用于当前页面的预填，提交动作留给用户。
  async function fill(secret,text){
    if(!safe()||!canvasReady())return false
    expectedY=secret?291:222
    if(!await ipcRenderer.invoke('login-click',secret))return false
    const end=performance.now()+1600
    while(safe()&&performance.now()<end){
      const field=document.activeElement
      if(!expectedY&&field instanceof HTMLInputElement&&(!secret||field.type==='password')){
        const types=secret?['password']:['text','email']
        const labels=secret?['密碼','密码']:
          ['電郵/賬號登錄','電郵/帳號登錄','邮箱/账号登录','电邮/账号登录','邮箱/帐号登录']
        const r=field.getBoundingClientRect()
        if(!types.includes(field.type)||!labels.includes(field.placeholder)||field.value||
           field.disabled||field.readOnly||(field.maxLength>=0&&text.length>field.maxLength)||
           Math.abs(r.left-736)>12||Math.abs(r.top-(secret?314:236))>16||
           Math.abs(r.width-243)>20)return false
        field.value=text
        field.dispatchEvent(new Event('input',{bubbles:true}))
        return field.value===text
      }
      await wait(30)
    }
    return false
  }
  ipcRenderer.once('login-cancel',cancel)
  window.addEventListener('pointerdown',pointer,true)
  window.addEventListener('keydown',cancel,true)
  window.addEventListener('blur',cancel)
  try{
    while(safe()&&empty()){
      if(canvasReady()){
        const account=await ipcRenderer.invoke('login-probe')
        if(account===null)return
        if(account){
          if(!empty()||!await fill(false,account.email))return
          await wait(220)
          if(!safe()||!(document.activeElement instanceof HTMLInputElement)||
             document.activeElement.value!==account.email)return
          ok=await fill(true,account.password)
          return
        }
      }
      await wait(900)
    }
  }catch{
    // 不转发含有输入框内容的异常。
  }finally{
    window.removeEventListener('pointerdown',pointer,true)
    window.removeEventListener('keydown',cancel,true)
    window.removeEventListener('blur',cancel)
    ipcRenderer.removeListener('login-cancel',cancel)
    ipcRenderer.send('login-end',ok)
  }
})
