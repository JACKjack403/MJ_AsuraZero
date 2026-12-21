"""一次性填入专用网页的邮箱和密码。登录始终由用户确认。"""

from dataclasses import dataclass
from time import monotonic

import pywintypes
import win32cred as cred

from web_session import ENTRY, VIEW

TARGET = "AsuraZero/game.maj-soul.com/1"


@dataclass(frozen=True, repr=False)
class Account:
    email: str
    password: str

    def __post_init__(self):
        parts = self.email.split("@")
        if len(parts) != 2 or not all(parts) or any(c.isspace() for c in self.email):
            raise ValueError("请输入完整的邮箱地址。")
        if not self.password or any(c in self.password for c in "\r\n\0"):
            raise ValueError("请输入密码。")
        if len(self.password.encode("utf-16-le")) > 40:
            raise ValueError("网页版密码框最多允许 20 个字符，请检查密码。")


def load_account():
    try:
        item = cred.CredRead(TARGET, cred.CRED_TYPE_GENERIC)
    except pywintypes.error as exc:
        if exc.winerror == 1168:
            return None
        raise
    return Account(item["UserName"], item["CredentialBlob"].decode("utf-16-le"))


def save_account(account):
    if account is None:
        try:
            cred.CredDelete(TARGET, cred.CRED_TYPE_GENERIC)
        except pywintypes.error as exc:
            if exc.winerror != 1168:
                raise
        return
    cred.CredWrite({
        "Type": cred.CRED_TYPE_GENERIC,
        "TargetName": TARGET,
        "UserName": account.email,
        "CredentialBlob": account.password,
        "Persist": cred.CRED_PERSIST_LOCAL_MACHINE,
    }, 0)


def login_screen(png):
    """仅在填入前检查空白表单。截图只在内存中解码。"""
    import cv2
    import numpy as np
    import end_text

    image = cv2.imdecode(np.frombuffer(png, np.uint8), cv2.IMREAD_COLOR)
    if image is None or image.shape[:2] != (330, 390):
        return False
    # 邮箱标签的蓝色下划线和进入按钮的金色底。避开加载动画和手机号页。
    if image[48:51, 31:136, 0].mean() < 140 or image[265:309, 30:258, 2].mean() < 145:
        return False
    boxes = (image[72:112, 28:199], image[144:179, 28:87], image[150:181, 280:361])
    (email, a), (password, b), (forgot, c) = end_text._read(boxes)
    return (
        min(a, b, c) > 0.65
        and email.startswith(("電郵", "邮箱", "电邮", "郵箱"))
        and password in ("密码", "密碼")
        and forgot in ("忘记密码", "忘記密碼")
    )


# Unity 点击后才挂载原生输入框。检查和写入在同一浏览器事件中完成，
# 防止控件切换或焦点改变后把密码送到其他控件。无按键、剪贴板和提交操作。
_FILL = """([url, secret, text]) => {
    const field = document.activeElement;
    const types = secret ? ['password'] : ['text', 'email'];
    const labels = secret ? ['密碼', '密码'] :
        ['電郵/賬號登錄','電郵/帳號登錄','邮箱/账号登录','电邮/账号登录','邮箱/帐号登录'];
    if (location.href !== url || window !== top || !document.hasFocus() ||
        innerWidth !== 1152 || innerHeight !== 720 ||
        !(field instanceof HTMLInputElement) || !types.includes(field.type) ||
        !labels.includes(field.placeholder) || field.value || field.disabled || field.readOnly ||
        (field.maxLength >= 0 && text.length > field.maxLength)) return false;
    const rect = field.getBoundingClientRect();
    if (Math.abs(rect.left - 736) > 12 || Math.abs(rect.top - (secret ? 314 : 236)) > 16 ||
        Math.abs(rect.width - 243) > 20) return false;
    field.value = text;
    field.dispatchEvent(new Event('input', {bubbles: true}));
    return field.value === text;
}"""


def autofill(page, account, cancel, timeout=75):
    """只在新开的、尺寸及地址均未变化的单页窗口尝试一次。"""
    def safe():
        return (
            not cancel.is_set() and not page.is_closed()
            and page.url == ENTRY and page.context.pages == [page]
            and page.viewport_size == {"width": VIEW[0], "height": VIEW[1]}
        )

    deadline = monotonic() + timeout
    canvas = page.locator("canvas#unity-canvas")
    while safe() and monotonic() < deadline:
        if page.locator("input:focus, textarea:focus").count():
            return False
        if canvas.count() == 1 and canvas.bounding_box() == {
            "x": 0, "y": 36, "width": 1152, "height": 648,
        }:
            region = page.screenshot(
                clip={"x": 710, "y": 130, "width": 390, "height": 330}, timeout=2500
            )
            if login_screen(region):
                break
        page.wait_for_timeout(900)
    else:
        return False
    for secret, y, text in [(False, 222, account.email), (True, 291, account.password)]:
        if not safe() or not page.evaluate("document.hasFocus()"):
            return False
        if secret:
            if not page.evaluate(
                "mail => document.activeElement instanceof HTMLInputElement && "
                "document.activeElement.value === mail", account.email
            ):
                return False
        elif page.locator("input:focus, textarea:focus").count():
            return False
        page.mouse.click(830, y)
        page.locator("input:focus" + ("[type=password]" if secret else "")).wait_for(
            state="attached", timeout=1600
        )
        if not safe() or not page.evaluate(_FILL, [ENTRY, secret, text]):
            return False
        page.wait_for_timeout(220)
    return safe()
