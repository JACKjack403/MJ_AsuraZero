const {ipcRenderer,contextBridge}=require('electron')
const pending=[]
let listener
ipcRenderer.on('update',(_e,data)=>{if(listener)listener(data);else pending.push(data)})
// 预览页注册监听器前先缓存主进程更新，注册时按顺序补发。页面只拿到这里列出的接口。
contextBridge.exposeInMainWorld('control',{
  listen:fn=>{listener=fn;pending.splice(0).forEach(fn)},
  command:(kind,value)=>ipcRenderer.send('command',kind,value)
})
