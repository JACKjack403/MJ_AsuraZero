// 只在隐藏任务期间回报可信鼠标事件，不读取键盘、账号、网页文本或页面对象。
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
