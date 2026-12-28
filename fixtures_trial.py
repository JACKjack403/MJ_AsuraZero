"""只生成本地模拟牌桌，生成过程不启动浏览器。"""
from pathlib import Path
import json
import os
import re
from unittest.mock import patch

os.environ['OPENCV_OPENCL_RUNTIME'] = 'disabled'
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from tools.check_web import scene, check_exchange, screen, SOUL, VIEW, HEIGHT, TOP, SIZE

folder = Path(__file__).resolve().parent / 'out' / 'electron' / 'fixtures'
folder.mkdir(parents=True, exist_ok=True)


class Collected(Exception):
    pass


class Fixture:
    base = None

    # 这是离线页面的素材入口，测试把受控画面送给正常识别流程，不能据此推断真实网络延迟。
    def set_content(self, html):
        waiting = self.base.copy()
        waiting[354:386, 413:510] = (60, 100, 30)
        im = Image.fromarray(waiting[:, :, ::-1])
        ImageDraw.Draw(im).text((457, 366), "等待中", "white",
                                font=ImageFont.truetype("msyhbd.ttc", 16), anchor="mm")
        wait = screen(np.asarray(im)[:, :, ::-1])
        pattern = re.compile(r'if\(actions.length===4\) view.src=("[^"]+");')
        finish = pattern.search(html)[1]
        for label, attempt in [('exchange', 4), ('retry', 5), ('unanswered', None)]:
            transition = (f'if(actions.length==={attempt}){{view.src="data:image/png;base64,{wait}";'
                          f'setTimeout(()=>{{view.src={finish}}},900)}}') if attempt else ''
            (folder/(label+'.html')).write_text(pattern.sub(transition, html), encoding='utf-8')
        # 真实换牌可能先撤掉标题、侧栏和旧手牌，数秒后才显示等待文字。
        hidden = waiting.copy()
        hidden[260:406, :60] = hidden[325:390, 340:567] = hidden[433:, :] = (60, 100, 30)
        pending = Image.fromarray(hidden[:, :, ::-1])
        ImageDraw.Draw(pending).text((457, 366), "等待中", "white",
                                     font=ImageFont.truetype("msyhbd.ttc", 16), anchor="mm")
        delayed = screen(np.asarray(pending)[:, :, ::-1])
        transition = (f'if(actions.length===4){{view.src="data:image/png;base64,{screen(hidden)}";'
                      f'setTimeout(()=>{{view.src="data:image/png;base64,{delayed}"}},3100);'
                      f'setTimeout(()=>{{view.src={finish}}},4300)}}')
        (folder/'delayed.html').write_text(pattern.sub(transition, html), encoding='utf-8')
        raise Collected


def with_clock(frame):
    if Fixture.base is None:
        Fixture.base = frame.copy()
    if not frame[330, 700].any():
        return screen(frame)
    im = Image.fromarray(frame[:, :, ::-1])
    draw = ImageDraw.Draw(im)
    draw.text((754, 432), "5", "white", font=ImageFont.truetype("arialbd.ttf", 56), anchor="rs")
    draw.text((759, 432), "+20", "#ffd43b", font=ImageFont.truetype("arialbd.ttf", 32), anchor="ls")
    return screen(np.asarray(im)[:, :, ::-1].copy())


try:
    with patch("tools.check_web.screen", with_clock):
        check_exchange(Fixture(), None, SOUL)
except Collected:
    # 通过独立牌例计算预期位置，避免测试页对任意点击都响应而漏检。
    from strategy import exchange
    import vision
    hand = "2m 3m 4m 4p 0p 6p 6s 7s 8s 5z 5z 3z 4z".split()
    points = [(vision.SLOTS[i], 503) for i in exchange(hand)] + [(618, 414)]
    (folder/'expected.json').write_text(json.dumps([
        [round(x*VIEW[0]/SIZE[0]), TOP+round(y*HEIGHT/SIZE[1])]
        for x,y in points
    ]),encoding='utf-8')
for label, urgent in [('normal', False), ('urgent', True)]:
    (folder/(label+'.html')).write_text(scene(SOUL, urgent=urgent), encoding='utf-8')
(folder/'series.html').write_text(scene(SOUL, rematch=True), encoding='utf-8')

# 只在移动到手牌时遮住标题。移动后的复核和点击后的余牌确认都必须依靠牌局记录。
loss = scene(SOUL) + """
<div id="cover" style="display:none;position:absolute;inset:78px auto auto 0;
width:300px;height:113px;background:#be3823;pointer-events:none"></div>
<script>
document.addEventListener('mousemove',e=>{
  if(e.clientY>600)cover.style.display='block'
})
</script>"""
(folder/'title-loss.html').write_text(loss, encoding='utf-8')

# 回合灯每周期熄灭多帧，撤走遮挡前应无输入，撤走后同一任务能恢复。
pulse = scene(SOUL) + """
<div id="obstruction" style="position:absolute;top:550px;left:0;width:100%;height:170px;background:#24242e"></div>
<div id="lamp" style="position:absolute;top:336px;left:526px;width:100px;height:18px;
background:#1e643c"></div>
<script>window.pulseTimer=setInterval(()=>lamp.hidden=!lamp.hidden,350)</script>"""
(folder/'unread.html').write_text(pulse, encoding='utf-8')

# 第一个悬停目标的牌面始终不可读。只有移动到其他牌位才应实际按下。
reroute = scene(SOUL).replace("window.hovered=cx;", """
      window.hovered=cx;
      if (!window.failedX) window.failedX=cx;
      if (cx===window.failedX) {
        ctx.fillStyle='#4c445a';
        ctx.fillRect(6,20,44,52);
      }
""")
(folder/'reroute.html').write_text(reroute, encoding='utf-8')


def missing_switch(frame):
    frame = frame.copy()
    frame[310:321, 12:26] = frame[340:351, 12:26]
    return screen(frame)


with patch("tools.check_web.screen", missing_switch):
    (folder/'missing.html').write_text(scene(SOUL), encoding='utf-8')
blocked = scene(SOUL).replace("if(e.clientY>=615 && e.clientY<=660){", "window.showRest=()=>{")
assert "window.showRest" in blocked
# 模拟同一手牌不变、回合灯每秒暗几帧。旧逻辑会在每次复亮后重新出牌。
blocked += """<div id="pulse" style="display:none;position:absolute;background:#1e643c;
  top:336px;left:526px;width:100px;height:18px"></div>
<script>
  document.addEventListener('click',()=>{
    let dark=()=>{pulse.style.display='block';setTimeout(()=>pulse.style.display='none',320)}
    setTimeout(dark,45)
  })
</script>"""
(folder/'blocked.html').write_text(blocked, encoding='utf-8')
rendered = scene(SOUL).replace('document.onclick=e=>{', '''
    const canvas = document.createElement('canvas')
    canvas.width=1152;canvas.height=720
    canvas.style.cssText='position:absolute;inset:0'
    document.body.append(canvas)
    let hovered,held,pressed=false
    canvas.onmousemove=e=>{
      hovered=null
      requestAnimationFrame(()=>hovered=e.clientX)
    }
    canvas.onmousedown=e=>{
      if(!e.isTrusted||!document.hasFocus()||hovered!==e.clientX)return
      pressed=true
      requestAnimationFrame(()=>{if(pressed)held=e.clientX})
    }
    canvas.onmouseup=e=>{pressed=false}
    canvas.onclick=e=>{
      if(!e.isTrusted||held!==e.clientX||pressed)return
''')
(folder/'rendered.html').write_text(rendered, encoding='utf-8')
(folder/'unknown.html').write_text('<body style="background:#353742">未进入牌桌</body>', encoding='utf-8')
