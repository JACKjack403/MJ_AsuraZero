"""只校正当前 Electron 牌桌预览的直属 D3D 绘图层。"""

import ctypes
import sys
from time import sleep

import win32con as con
import win32gui as gui
import win32process


# 进程、类名和标题用于限定本次任务的预览窗口，不能把其他 Chromium 窗口的绘图层当成目标。
def sample(hwnd, owner, gpu):
    if (win32process.GetWindowThreadProcessId(hwnd)[1] != owner
            or gui.GetClassName(hwnd) != "Chrome_WidgetWin_1"
            or gui.GetWindowText(hwnd) != "AsuraZero · 牌桌预览"
            or gui.GetParent(hwnd) or gui.IsIconic(hwnd)):
        return None
    child = gui.FindWindowEx(hwnd, 0, "Intermediate D3D Window", None)
    if (not child or gui.GetParent(child) != hwnd
            or win32process.GetWindowThreadProcessId(child)[1] != gpu
            or gui.FindWindowEx(hwnd, child, "Intermediate D3D Window", None)):
        return None
    left, top, right, bottom = gui.GetWindowRect(child)
    width, height = right - left, bottom - top
    _, _, cw, ch = gui.GetClientRect(hwnd)
    # Chromium 调整大小时可能保留比客户区更大的绘图缓冲区。
    if not (0 < cw <= width and 0 < ch <= height):
        return None
    return child, width, height, cw, ch, gui.ScreenToClient(hwnd, (left, top))


def align(hwnd, owner, gpu):
    # 首次显示时子窗可能尚未创建，调整大小时客户区和绘图层也可能短暂不同步。
    previous = None
    for attempt in range(6):
        if attempt:
            sleep(.12)
        current = sample(hwnd, owner, gpu)
        if current:
            child, width, height, cw, ch, (x, y) = current
            if x <= 0 and y <= 0 and x + width >= cw and y + height >= ch:
                return  # 绘图层完整覆盖客户区，无需移动。
        if current and current == previous:
            flags = (con.SWP_NOSIZE | con.SWP_NOACTIVATE | con.SWP_NOZORDER
                     | con.SWP_NOOWNERZORDER | con.SWP_ASYNCWINDOWPOS)
            gui.SetWindowPos(child, 0, 0, 0, 0, 0, flags)
            sleep(.12)
            after = sample(hwnd, owner, gpu)
            return current[-1], after[-1] if after else None
        previous = current


if __name__ == "__main__":
    # 使用物理像素。一切检查都在独立进程内，不改变主面板或游戏的 DPI。
    ctypes.windll.user32.SetThreadDpiAwarenessContext(ctypes.c_void_p(-4))
    try:
        result = align(*map(int, sys.argv[1:]))
        if result:
            print(*result)
    except gui.error:
        # 关闭预览或退出时句柄可能刚好失效。
        pass
