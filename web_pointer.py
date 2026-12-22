"""专用页指针在待机时停在模拟位置，仅在抓图期间隐藏。"""

from playwright.sync_api import Error


_INSTALL = """() => {
    const host = document.createElement('div');
    host.setAttribute('aria-hidden', 'true');
    host.style.cssText = 'all:initial;position:fixed;inset:0;overflow:hidden;' +
        'pointer-events:none!important;z-index:2147483647;visibility:hidden';
    const root = host.attachShadow({mode:'closed'});
    root.innerHTML = `
      <style>
        * {pointer-events:none!important;position:absolute;left:0;top:0}
        svg {overflow:visible;filter:drop-shadow(0 2px 2px #00152399)}
        #ring {width:42px;height:42px;margin:-24px;border:3px solid #ffe066;
          border-radius:50%;box-shadow:0 0 0 1px #55340c99,0 0 14px #ffad3177;
          background:#ffbf3026;opacity:0}
      </style>
      <div id="ring"></div>
      <svg width="32" height="36" viewBox="0 0 32 36">
        <path d="M0 0 L25 15 L14 17 L21 29 L15 32 L8 20 L1 28 Z"
          fill="#13ddff" stroke="#002f47" stroke-width="5" stroke-linejoin="round"/>
        <path d="M0 0 L25 15 L14 17 L21 29 L15 32 L8 20 L1 28 Z"
          fill="#13ddff" stroke="white" stroke-width="2.3" stroke-linejoin="round"/>
      </svg>`;
    const cursor = root.querySelector('svg'), ring = root.getElementById('ring');
    document.documentElement.append(host);
    let active = false;
    function show(x, y) {
        cursor.style.transform = 'translate(' + x + 'px,' + y + 'px)';
        host.style.visibility = 'visible';
    }
    function indicate(event) {
        if (!active || !event.isTrusted) return;
        show(event.clientX, event.clientY);
        if (event.type === 'mousedown') {
            ring.style.left = event.clientX + 'px';
            ring.style.top = event.clientY + 'px';
            ring.getAnimations().forEach(a => a.cancel());
            ring.animate([{opacity:1,transform:'scale(.5)'},{opacity:1,offset:.45},
                          {opacity:0,transform:'scale(1.35)'}], {duration:420});
        }
    }
    window.addEventListener('mousemove', indicate, true);
    window.addEventListener('mousedown', indicate, true);
    return {
        show,
        arm() { active = true; },
        hide() { active = false; host.style.visibility = 'hidden'; },
        remove() {
            window.removeEventListener('mousemove', indicate, true);
            window.removeEventListener('mousedown', indicate, true);
            host.remove();
        }
    };
}"""


class Pointer:
    def __init__(self, page):
        self.page = page
        self.handle = None
        self.active = False

    def _ensure_handle(self):
        if self.handle is None:
            self.handle = self.page.evaluate_handle(_INSTALL)
        return self.handle

    def arm(self):
        if not self.active:
            self._ensure_handle().evaluate("p => p.arm()")
            self.active = True

    def capture(self, grab, pos):
        if self.handle is not None:
            self.handle.evaluate("p => p.hide()")
            self.active = False
        try:
            return grab()
        finally:
            # 仅还原提示，不发送鼠标事件，也不在待机时跟随真实鼠标。
            self._ensure_handle().evaluate("(p, [x, y]) => p.show(x, y)", [pos.x, pos.y])

    def close(self):
        if self.handle is not None:
            try:
                self.handle.evaluate("p => p.remove()")
            except Error:
                # 页面关闭或导航后，旧文档中的元素和监听器已销毁。
                pass
            finally:
                self.handle.dispose()
                self.handle = None
                self.active = False
