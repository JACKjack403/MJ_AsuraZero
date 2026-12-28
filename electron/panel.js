'use strict'
const $=id=>document.getElementById(id)
const trail=[]
let clearTrail,stale
function reset(){
  clearTimeout(clearTrail)
  clearTimeout(stale)
  trail.length=0
  $('board').removeAttribute('src')
  $('tail').removeAttribute('points')
  $('cursor').setAttribute('visibility','hidden')
  $('frameState').textContent='等待核验牌桌'
  $('time').textContent='—'
}
// 轨迹和按下圆环只覆盖在预览图上。识别端收到的是主进程传回的原始像素。
function point({x,y,down}){
  trail.push([x,y])
  if(trail.length>22)trail.shift()
  $('tail').setAttribute('points',trail.join(' '))
  $('cursor').setAttribute('transform','translate('+x+' '+y+')')
  $('cursor').setAttribute('visibility','visible')
  $('ring').setAttribute('stroke',down?'#ffad51':'#86ffe1')
  $('ring').setAttribute('r',down?23:16)
  clearTimeout(clearTrail)
  clearTrail=setTimeout(()=>{trail.length=0;$('tail').removeAttribute('points')},650)
}
$('manual').onclick=()=>window.control.command('manual')
window.control.listen(({kind,value})=>{
  if(kind==='preview'){
    $('board').src='data:image/jpeg;base64,'+value
    $('frameState').textContent='正在接收画面'
    clearTimeout(stale)
    stale=setTimeout(()=>{$('frameState').textContent='画面暂未更新'},1500)
  }else if(kind==='pointer')point(value)
  else if(kind==='clock'){
    const [,sec,reserve,,inReserve]=value
    $('time').textContent=(inReserve?'长考 ':'')+sec+(reserve==null?'':' + '+reserve)+' s'
  }else if(['active','returned','clear'].includes(kind))reset()
})