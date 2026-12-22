const {ipcRenderer,contextBridge}=require('electron')
const pending=[]
let listener
ipcRenderer.on('update',(_e,data)=>{if(listener)listener(data);else pending.push(data)})
contextBridge.exposeInMainWorld('control',{
  listen:fn=>{listener=fn;pending.splice(0).forEach(fn)},
  command:(kind,value)=>ipcRenderer.send('command',kind,value)
})
