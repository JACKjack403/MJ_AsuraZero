"""AsuraZero 面板。后台任务只经消息队列更新界面。"""

import ctypes
from functools import partial
import math
import os
from pathlib import Path
import queue
import sys
import threading
import time
import tkinter as tk
import winsound
from tkinter import ttk
from background_options import ENABLED as BACKGROUND
from strategy import LEVELS, ORIGINAL
from login_fill import Account, load_account, save_account

BG = "#0d1420"
SURFACE = "#172130"
TITLE = "#edf4ff"
TEXT = "#d2dded"
MUTED = "#a0b3cc"
LINE = "#314259"
BLUE = "#78bfff"
ON_BLUE = "#091d31"
CONTROL = "#22334a"
HOVER = "#304862"
SELECTED = "#1f548a"
DISABLED = "#91a5bf"
GREEN = "#5ae1b4"
RED = "#ff90a0"
STOP_BG = "#452532"
MAX_GAMES = 99
POLL_MS = 80
IDLE_POLL_MS = 800
APP_TITLE = "AsuraZero · 修罗助手"


def _dark_title(window):
    """只设置当前窗口的标题栏，旧版 Windows 保留系统默认颜色。"""
    try:
        user = ctypes.windll.user32
        user.GetAncestor.restype = ctypes.c_void_p
        hwnd = ctypes.c_void_p(user.GetAncestor(ctypes.c_void_p(window.winfo_id()), 2))
        enabled = ctypes.c_int(1)
        # DWMWA_USE_IMMERSIVE_DARK_MODE
        ctypes.windll.dwmapi.DwmSetWindowAttribute(
            hwnd, 20, ctypes.byref(enabled), ctypes.sizeof(enabled)
        )
    except (AttributeError, OSError):
        pass


def _sound():
    try:
        winsound.PlaySound("SystemExclamation", winsound.SND_ALIAS | winsound.SND_ASYNC)
    except RuntimeError:
        try:
            winsound.MessageBeep()
        except RuntimeError:
            pass  # 没有可用的音频设备时仍保留弹窗。


# 后台任务通过队列回报状态。窗口控件由面板线程更新，避免工作线程在关闭窗口时继续访问控件。
def _worker(games, record, stop, events, random_mouse, level, web=None, *, show_pointer=False):

    def emit(kind, value):
        events.put((kind, value))

    try:
        from runner import run

        if stop.is_set():
            return
        if web is None:
            run(games, record, stop, emit, random_mouse=random_mouse, level=level)
        else:
            from web_session import light_worker

            with light_worker():
                run(games, record, stop, emit, random_mouse=random_mouse, level=level, web=web,
                    show_pointer=show_pointer)
    except Exception as exc:
        if stop.is_set() or getattr(exc, "manual_stop", False):
            emit("log", str(exc) or "已手动停止")
        elif web is not None and type(exc).__module__.startswith("playwright"):
            emit("error", "网页已关闭、加载超时或连接中断，已停止。请检查专用浏览器。")
        else:
            emit("error", str(exc) or type(exc).__name__)
    finally:
        emit("finished", None)


class Panel:
    def __init__(self, root):
        self.root = root
        root.title(APP_TITLE)
        root.configure(bg=BG)
        (sw, sh) = (root.winfo_screenwidth(), root.winfo_screenheight())
        self.scale = min(root.winfo_fpixels("1i") / 96, (sw - 48) / 900, (sh - 100) / 740)
        p = self.px
        self.pad = p(20)
        self.events = queue.Queue()
        self.stop = threading.Event()
        self.busy = self.closing = self.failed = False
        self.alert = None
        self.alert_running = False
        self.target = 1
        self.completed = 0
        self.worst = 0.0
        self.count = tk.StringVar(value="1")
        self.record = tk.BooleanVar(value=False)
        self.random_mouse = tk.BooleanVar(value=True)
        self.show_pointer = tk.BooleanVar(value=True)
        self.level = tk.StringVar(value=ORIGINAL)
        self.mode = tk.StringVar(value="desktop")
        self.electron = None
        self.preview_board = tk.BooleanVar(value=False)
        self.web = None
        self.account = None
        self.remember = False
        self.connection = "off"
        self.health_pending = False
        self.health_at = 0
        self._header()
        self._mode_bar()
        self._footer()
        body = tk.Frame(root, bg=BG)
        body.pack(fill="both", expand=True, padx=self.pad, pady=self.pad)
        body.grid_rowconfigure(0, weight=1)
        body.grid_columnconfigure(1, weight=1)
        settings = self._card(body)
        settings.grid(row=0, column=0, sticky="nsew", padx=(0, p(16)))
        info = self._card(body)
        info.grid(row=0, column=1, sticky="nsew")
        self._settings(settings)
        self._details(info)
        self.count.trace_add("write", self._preview)
        self._lock(False)
        if "--self-check" not in sys.argv:
            try:
                self.account = load_account()
                self.remember = self.account is not None
            except Exception:
                self._write("无法读取 Windows 凭据，请检查网页账号设置或手动登录。", "hint")
        self._write("请先进入友人场或比赛场的「修罗之战」，再点击「开始」。")
        self._mode_changed()
        root.update_idletasks()
        _dark_title(root)
        width = max(p(884), root.winfo_reqwidth())
        height = max(p(656), root.winfo_reqheight())
        root.minsize(width, height)
        root.geometry(
            f"{width}x{height}+{max(0, (sw - width) // 2)}+{max(0, (sh - height) // 2 - 24)}"
        )
        root.protocol("WM_DELETE_WINDOW", self.close)
        root.bind("<F12>", self._desktop_cancel)
        root.bind("<Escape>", self._desktop_cancel)
        self._drain_id = None
        self._schedule_drain()

    def px(self, n):
        return max(1, round(n * self.scale))

    def font(self, n, bold=False):
        return ("Microsoft YaHei UI", -self.px(n), "bold" if bold else "normal")

    def _label(self, parent, text, size=14, color=TEXT, bold=False, **kw):
        return tk.Label(
            parent,
            text=text,
            bg=parent["bg"],
            fg=color,
            font=self.font(size, bold),
            bd=0,
            padx=0,
            pady=0,
            **kw,
        )

    def _button(self, parent, text, command, color=BLUE, bg=CONTROL, size=14):
        return tk.Button(
            parent,
            text=text,
            command=command,
            fg=color,
            bg=bg,
            activeforeground=color,
            activebackground="#a1d5ff" if bg == BLUE else STOP_BG if color == RED else HOVER,
            font=self.font(size, True),
            disabledforeground=DISABLED,
            cursor="hand2",
            bd=0,
            relief="flat",
            highlightthickness=0,
            padx=self.px(10),
            pady=self.px(6),
        )

    def _card(self, parent):
        return tk.Frame(
            parent,
            bg=SURFACE,
            highlightbackground=LINE,
            highlightthickness=1,
            padx=self.pad,
            pady=self.pad,
        )

    def _line(self, parent, gap=16):
        tk.Frame(parent, bg=LINE, height=1).pack(fill="x", pady=self.px(gap))

    def _header(self):
        p = self.px
        bar = tk.Frame(self.root, bg=SURFACE, padx=p(23), pady=p(16))
        bar.pack(fill="x")
        mark = tk.Canvas(bar, bg=SURFACE, highlightthickness=0, width=p(39), height=p(42))
        mark.pack(side="left", padx=(0, p(10)))
        for x, y, fill, line in ((6, 6, BLUE, BLUE), (2, 2, CONTROL, BLUE)):
            mark.create_rectangle(
                p(x), p(y), p(x + 27), p(y + 34), fill=fill, outline=line, width=p(1.5)
            )
        mark.create_text(p(15.5), p(18), text="中", fill=BLUE, font=self.font(21, True))
        self._label(bar, APP_TITLE, 21, TITLE, True).pack(side="left")
        self.badge = self._label(bar, "●  待机", 13, BLUE, True)
        self.badge.configure(bg=CONTROL, padx=p(13), pady=p(5))
        self.badge.pack(side="right")
        tk.Frame(self.root, bg=LINE, height=1).pack(fill="x")

    def _mode_bar(self):
        p = self.px
        row = tk.Frame(self.root, bg=SURFACE, padx=p(23), pady=p(10))
        row.pack(fill="x")
        self._label(row, "操作方式", 14, TITLE, True).pack(side="left", padx=(0, p(14)))
        self.mode_buttons = []
        for value, title in (("desktop", "客户端前台"), ("web", "网页版后台"),
                             ("electron", "Electron 隐藏")):
            item = tk.Radiobutton(
                row, text=title, value=value, variable=self.mode, command=self._mode_changed,
                indicatoron=False, bd=0, bg=BG, fg=TITLE, selectcolor=SELECTED,
                activebackground=HOVER, activeforeground=TITLE, disabledforeground=TEXT,
                font=self.font(14, True), cursor="hand2",
                highlightthickness=0, padx=p(10), pady=p(7),
            )
            item.pack(side="left")
            self.mode_buttons.append(item)
        self.web_button = self._button(row, "打开网页版雀魂", self._toggle_web)
        self.web_button.pack(side="right")
        self.web_status = self._label(row, "网页未连接", 13, MUTED)
        self.web_status.pack(side="right", padx=p(12))
        self.account_button = self._button(row, "网页账号", self._account_dialog)
        self.account_button.pack(side="right")
        tk.Frame(self.root, bg=LINE, height=1).pack(fill="x")

    def _desktop_cancel(self, _):
        if self.mode.get() == "desktop":
            self.cancel()

    def _mode_changed(self):
        web = self.mode.get() == "web"
        hidden = self.mode.get() == "electron"
        self.pointer_option.configure(
            text=" 牌桌预览" if hidden else " 网页指针",
            variable=self.preview_board if hidden else self.show_pointer,
        )
        self.go.configure(text="隐藏并开始" if hidden else "开始")
        self.halt.configure(text="接管" if hidden else "停止")
        self.clock.configure(text="")
        if hidden:
            self.key.configure(text="Ctrl + Alt + F9")
            self.key_hint.configure(text="停止并接管    ·    入桌后按 F8 隐藏并开始")
            self.status.configure(text="打开 Electron 后保持窗口在前台，填好后自行点击「进入游戏」。"
                                  if self.account else "可设置「网页账号」自动填写，或打开 Electron 手动登录。")
            self._refresh_web()
            return
        self.key.configure(text="防误触" if web else "F12")
        self.key_hint.configure(text="运行中锁定专用网页    ·    点击「停止」接管" if web
                                else "立即停止    ·    切换到其他窗口也会停止")
        self.status.configure(text=(
            ("打开网页后请保持浏览器在前台，填好后自行点击「进入游戏」。"
             if self.account else "可先设置「网页账号」自动填写，或直接打开网页手动登录。")
            if web else "手动进入首局后开始。运行时请保持雀魂客户端在前台。"
        ))
        self._refresh_web()

    def _refresh_web(self):
        self.account_button.configure(
            text="网页账号 · 已设置" if self.account else "网页账号",
            state="disabled" if self.busy or self.electron or self.connection in ("pending", "filling") else "normal",
        )
        if self.mode.get() == "electron":
            client = self.electron
            ready = bool(client and client.ready and not client.closing and not client.filling)
            enabled = ready and not self.busy
            self.pointer_option.configure(state="normal")
            self.go.configure(state="normal" if enabled else "disabled", bg=BLUE if enabled else BG)
            self.web_button.configure(
                text="取消填写" if client and client.filling else "关闭 Electron" if client else "打开 Electron",
                state="disabled" if self.busy or (client and client.closing) else "normal")
            self.web_status.configure(
                text="● 隐藏运行" if self.busy else "等待登录页…" if client and client.filling else "● 已就绪" if ready else
                     "准备中…" if client else "未连接",
                fg=GREEN if ready or self.busy else MUTED)
            for button in self.mode_buttons:
                button.configure(state="disabled" if client or self.busy else "normal")
            return
        web = self.mode.get() == "web"
        self.mode_buttons[2].configure(
            state="disabled" if self.busy or self.connection != "off" else "normal")
        self.pointer_option.configure(state="normal" if web and not self.busy else "disabled")
        linked = self.connection == "ready"
        filling = self.connection == "filling"
        pending = self.connection in ("pending", "filling")
        self.web_status.configure(
            text={"off": "网页未连接", "ready": "●  网页已连接", "pending": "正在处理…",
                  "filling": "等待登录页…"}[self.connection],
            fg=GREEN if linked else MUTED,
        )
        self.web_button.configure(
            text="取消填写" if filling else "关闭专用网页" if linked else "打开网页版雀魂",
            state="normal" if filling or (not self.busy and not pending and (web or linked)) else "disabled",
        )
        enabled = not self.busy and not pending and (not web or linked)
        self.go.configure(state="normal" if enabled else "disabled", bg=BLUE if enabled else BG)

    def _account_dialog(self):
        if self.busy or self.electron or self.connection not in ("off", "ready"):
            return
        hidden = self.mode.get() == "electron"
        win = tk.Toplevel(self.root, bg=SURFACE)
        win.withdraw()
        win.title("AsuraZero · 网页账号")
        win.transient(self.root)
        win.resizable(False, False)
        p = self.px
        box = tk.Frame(win, bg=SURFACE, padx=p(24), pady=p(22))
        box.pack(fill="both")
        self._label(box, "登录时自动填写", 19, TITLE, True).pack(anchor="w")
        self._label(box, "网页版后台和 Electron 隐藏共用，由你点击「进入游戏」。",
                    13, MUTED).pack(anchor="w", pady=(p(6), p(18)))

        def field(label, hidden=False):
            self._label(box, label, 14, TITLE, True).pack(anchor="w")
            border = tk.Frame(box, bg=BG, highlightbackground=LINE, highlightthickness=1)
            border.pack(fill="x", pady=(p(5), p(14)))
            entry = tk.Entry(border, bg=BG, fg=TITLE, font=self.font(15), bd=0,
                             insertbackground=TITLE, selectbackground=SELECTED, selectforeground=TITLE,
                             show="●" if hidden else "", exportselection=False)
            entry.pack(fill="x", padx=p(10), pady=p(9))
            entry.bind("<FocusIn>", lambda _: border.configure(highlightbackground=BLUE))
            entry.bind("<FocusOut>", lambda _: border.configure(highlightbackground=LINE))
            return entry

        email = field("邮箱")
        password = field("密码 · 邮箱不变时可留空沿用" if self.account else "密码", True)
        if self.account:
            email.insert(0, self.account.email)
        remember = tk.BooleanVar(win, value=self.remember)
        tk.Checkbutton(box, text="在这台电脑上记住账号和密码", variable=remember,
                       font=self.font(14), bg=SURFACE, fg=TEXT, activebackground=SURFACE,
                       activeforeground=TITLE, selectcolor=CONTROL,
                       highlightthickness=0, bd=0).pack(anchor="w")
        self._label(box, "勾选后保存到 Windows 凭据管理器，取消勾选并保存后仅本次有效。",
                    12, MUTED, wraplength=p(390), justify="left").pack(anchor="w", pady=p(5))
        note = self._label(box, "", 13, RED, wraplength=p(390), justify="left")
        note.pack(anchor="w", pady=(0, p(9)))
        buttons = tk.Frame(box, bg=SURFACE)
        buttons.pack(fill="x")

        def close(*_):
            password.delete(0, "end")
            win.destroy()

        def apply(clear=False, launch=False):
            if clear:
                account = None
            else:
                name, secret = email.get().strip(), password.get()
                if not secret and self.account and self.account.email == name:
                    secret = self.account.password
                try:
                    account = Account(name, secret)
                except ValueError as exc:
                    note.configure(text=str(exc))
                    return
            persist = account is not None and remember.get()
            try:
                if persist or self.remember or clear:
                    save_account(account if persist else None)
            except Exception:
                note.configure(text="无法修改 Windows 凭据，原设置未变更。")
                return
            self.account, self.remember = account, persist
            close()
            if launch and not hidden:
                self.mode.set("web")
            self._mode_changed()
            message = "已清除网页账号。" if clear else "已设置网页账号，下次打开专用网页或 Electron 时自动填写。"
            self._write(message)
            if launch and self.connection == "off":
                self._toggle_web()

        if self.account:
            self._button(buttons, "清除账号", lambda: apply(clear=True), RED, SURFACE).pack(side="left")
        if self.connection == "off":
            self._button(buttons, "保存并打开 Electron" if hidden else "保存并打开网页", lambda: apply(launch=True),
                         ON_BLUE, BLUE).pack(side="right")
        self._button(buttons, "保存", apply).pack(side="right", padx=p(8))
        win.protocol("WM_DELETE_WINDOW", close)
        win.bind("<Escape>", close)
        win.update_idletasks()
        x = self.root.winfo_rootx() + (self.root.winfo_width() - win.winfo_reqwidth()) // 2
        y = self.root.winfo_rooty() + (self.root.winfo_height() - win.winfo_reqheight()) // 2
        win.geometry(f"+{max(0, x)}+{max(0, y)}")
        _dark_title(win)
        win.deiconify()
        win.grab_set()
        (password if self.account else email).focus_set()

    def _toggle_web(self):
        if self.busy or self.connection == "pending":
            return
        self._dismiss()
        if self.mode.get() == "electron":
            if self.electron and self.electron.filling:
                self.electron.cancel_fill()
            elif self.electron:
                self.electron.close()
            else:
                from electron_session import ElectronSession
                try:
                    self.electron = ElectronSession(self.events, account=self.account)
                except OSError as exc:
                    self._write(str(exc), "error")
                    return
                self._schedule_drain()
                self._write("正在等待邮箱登录页，请保持 Electron 在前台。" if self.account else
                            "正在加载 Electron，请手动登录并进入首局。关闭游戏窗口后可切换模式。")
            self._refresh_web()
            return
        if self.connection == "filling":
            self.web.skip_fill.set()
            self.web_button.configure(state="disabled", text="正在取消…")
            return
        if self.web is None:
            from web_session import WebWorker

            self.web = WebWorker(self.events)
        closing = self.connection == "ready"
        self.connection = "pending"
        self._schedule_drain()
        self._refresh_web()
        if closing:
            self.web.disconnect()
        else:
            self.web.connect(self.account)

    def _footer(self):
        row = tk.Frame(self.root, bg=BG)
        row.pack(side="bottom", fill="x", padx=self.pad, pady=(0, self.px(16)))
        key = self._label(row, "F12", 12, TEXT, True)
        key.configure(
            bg=SURFACE,
            padx=self.px(7),
            pady=self.px(2),
            highlightbackground=LINE,
            highlightthickness=1,
        )
        key.pack(side="left")
        self.key = key
        self.key_hint = self._label(row, "", 13, MUTED)
        self.key_hint.pack(side="left", padx=self.px(8))
        self._label(row, "无法确认画面时停止操作", 13, MUTED).pack(side="right")

    def _settings(self, box):
        p = self.px
        self._label(box, "任务设置", 17, TITLE, True).pack(anchor="w")
        self.room_label = self._label(box, "修罗之战  ·  自动识别房间", 13, MUTED)
        self.room_label.pack(
            anchor="w", pady=(p(5), p(12))
        )
        self._label(box, "打牌策略", 14, TITLE, True).pack(anchor="w")
        mode = tk.Frame(box, bg=SURFACE)
        mode.pack(fill="x", pady=(p(6), p(4)))
        self.level_buttons = []
        for column in range(4):
            mode.columnconfigure(column, weight=1)
        for i, name in enumerate(LEVELS):
            button = tk.Radiobutton(
                mode,
                text=name,
                value=name,
                variable=self.level,
                indicatoron=False,
                bg=CONTROL,
                fg=TITLE,
                selectcolor=SELECTED,
                activebackground=HOVER,
                activeforeground=TITLE,
                disabledforeground=TEXT,
                bd=0,
                highlightthickness=0,
                pady=p(6),
                font=self.font(14, True),
                cursor="hand2",
            )
            button.grid(row=i // 4, column=min(i, 3), sticky="ew")
            self.level_buttons.append(button)
        hint = self._label(box, "", 12, MUTED)
        hint.pack(anchor="w", pady=(0, p(12)))

        def describe(*_):
            hint.configure(
                text=(
                    "原版策略 · 门清立直",
                    "进阶策略 · 比较有效进张",
                    "高级策略 · 攻守判断与吃碰杠",
                    "魂天 · 多巡推演、逐家分析与攻守判断",
                    "大果模式 · 快速进听，优先高打点",
                )[LEVELS.index(self.level.get())]
            )

        self.level.trace_add("write", describe)
        describe()
        self._label(box, "目标局数", 14, TITLE, True).pack(anchor="w")
        counter = tk.Frame(box, bg=SURFACE, highlightthickness=1, highlightbackground=LINE)
        counter.pack(fill="x", pady=(p(9), p(7)))
        self.minus = self._button(counter, "−", lambda: self._adjust(-1), size=17)
        self.minus.pack(side="left", fill="y", ipadx=p(4))
        self.plus = self._button(counter, "＋", lambda: self._adjust(1), size=17)
        self.plus.pack(side="right", fill="y", ipadx=p(4))
        self.entry = tk.Entry(
            counter,
            width=12,
            textvariable=self.count,
            justify="center",
            font=self.font(18, True),
            fg=TITLE,
            bg=BG,
            insertbackground=TITLE,
            selectbackground=SELECTED,
            selectforeground=TITLE,
            disabledbackground=BG,
            disabledforeground=TEXT,
            highlightthickness=0,
            bd=0,
            relief="flat",
        )
        self.entry.pack(side="left", fill="both", expand=True)
        self.entry.bind("<Return>", lambda event: self.start())
        self._label(box, "包含首局，达到目标后自动停止", 13, MUTED).pack(anchor="w")
        self._line(box)
        options = {
            "bg": SURFACE,
            "fg": TEXT,
            "activebackground": SURFACE,
            "activeforeground": TITLE,
            "disabledforeground": DISABLED,
            "selectcolor": CONTROL,
            "font": self.font(14),
            "bd": 0,
            "padx": 0,
            "pady": 0,
            "highlightthickness": 0,
            "cursor": "hand2",
        }
        mouse_row = tk.Frame(box, bg=SURFACE)
        mouse_row.pack(fill="x")
        self.mouse = tk.Checkbutton(
            mouse_row, text=" 随机鼠标操作", variable=self.random_mouse, **options
        )
        self.mouse.pack(side="left")
        self.pointer_option = tk.Checkbutton(
            mouse_row, text=" 网页指针", variable=self.show_pointer, command=self._monitor, **options
        )
        self.pointer_option.pack(side="right", padx=(p(8), 0))
        self._label(box, "随机落点、点击时间和待机轨迹", 12, MUTED).pack(
            anchor="w", pady=(p(5), p(12))
        )
        self.capture = tk.Checkbutton(box, text=" 保存调试截图", variable=self.record, **options)
        self.capture.pack(anchor="w")
        self._label(box, "截图保存在本地，可能包含昵称", 12, MUTED).pack(
            anchor="w", pady=(p(5), p(18))
        )
        buttons = tk.Frame(box, bg=SURFACE)
        buttons.pack(side="bottom", fill="x")
        self.halt = self._button(buttons, "停止", self.cancel, RED, STOP_BG, 15)
        self.halt.pack(side="right", ipadx=p(8), ipady=p(6))
        self.go = self._button(buttons, "开始", self.start, ON_BLUE, BLUE, 15)
        self.go.pack(side="left", expand=True, fill="x", ipady=p(6), padx=(0, p(8)))

    def _details(self, box):
        p = self.px
        self._label(box, "本次进度", 17, TITLE, True).pack(anchor="w")
        stats = tk.Frame(box, bg=SURFACE)
        stats.pack(fill="x", pady=(p(17), p(11)))
        values = []
        for i, (label, initial) in enumerate(
            [("已完成 / 目标", "0 / 1"), ("最近出牌", "—"), ("最慢出牌", "—")]
        ):
            stats.grid_columnconfigure(i, weight=1, uniform="stat")
            heading = self._label(stats, label, 13, MUTED)
            heading.grid(row=0, column=i, sticky="w")
            val = self._label(stats, initial, 23, BLUE if i == 0 else TITLE, True)
            val.grid(row=1, column=i, sticky="w", pady=(p(3), 0))
            values.append(val)
        (self.progress_text, self.latest, self.peak) = values
        self.bar = tk.Canvas(box, bg=LINE, height=p(5), highlightthickness=0)
        self.bar.pack(fill="x")
        self.bar.bind("<Configure>", lambda event: self._progress())
        self.status = self._label(
            box,
            "等待开始。每局结算后，未达目标时自动选择「再来一局」。",
            13,
            MUTED,
            justify="left",
            anchor="w",
            wraplength=p(480),
        )
        self.status.pack(fill="x", pady=(p(10), 0))
        self._line(box)
        line = tk.Frame(box, bg=SURFACE)
        line.pack(fill="x")
        self._label(line, "运行日志", 16, TITLE, True).pack(side="left")
        self.clock = self._label(line, "", 13, BLUE, True)
        self.clock.pack(side="left", padx=p(10))
        self.open_logs = self._button(line, "打开日志目录", self._open, BLUE, SURFACE, 13)
        self.open_logs.pack(side="right")
        area = tk.Frame(box, bg=SURFACE)
        area.pack(fill="both", expand=True, pady=(p(8), 0))
        style = ttk.Style(area)
        if "clam" in style.theme_names():
            style.theme_use("clam")
        style.configure("Dark.Vertical.TScrollbar", background="#455d78", troughcolor=BG,
                        bordercolor=BG, lightcolor=BG, darkcolor=BG, arrowcolor=TEXT)
        style.map("Dark.Vertical.TScrollbar", background=[("pressed", BLUE), ("active", "#587797")])
        scroll = ttk.Scrollbar(area, orient="vertical", style="Dark.Vertical.TScrollbar")
        self.log = tk.Text(
            area,
            wrap="char",
            selectbackground=SELECTED,
            selectforeground=TITLE,
            state="disabled",
            bd=0,
            bg=SURFACE,
            fg=TEXT,
            font=self.font(13),
            width=38,
            height=6,
            highlightthickness=0,
            yscrollcommand=scroll.set,
            spacing3=p(7),
            padx=0,
            pady=p(3),
        )
        self.log.tag_configure("time", foreground=MUTED, font=("Consolas", -p(13)))
        for tag, color in (("hint", MUTED), ("ok", GREEN), ("error", RED)):
            self.log.tag_configure(tag, foreground=color)
        scroll.configure(command=self.log.yview)
        scroll.pack(side="right", fill="y")
        self.log.pack(fill="both", expand=True)

    def _open(self):
        try:
            base = (
                Path(sys.executable if getattr(sys, "frozen", False) else __file__).resolve().parent
            )
            path = Path(getattr(sys.modules.get("runner"), "OUT", base / "out"))
            path.mkdir(parents=True, exist_ok=True)
            os.startfile(str(path))
            return
        except OSError as exc:
            self._write(str(exc), "error")

    def _write(self, message, tag=""):
        follow = self.log.yview()[1] >= 0.995
        self.log.configure(state="normal")
        self.log.insert("end", time.strftime("%H:%M:%S  "), "time")
        self.log.insert("end", str(message).strip() + "\n", tag)
        if int(self.log.index("end-1c").split(".")[0]) > 800:
            self.log.delete("1.0", "101.0")
        if follow:
            self.log.see("end")
        self.log.configure(state="disabled")

    def _amount(self):
        s = self.count.get().strip()
        if s.isdecimal() and len(s) <= len(str(MAX_GAMES)):
            return int(s)
        return 0

    def _dismiss(self):
        if self.alert is not None:
            self.alert.destroy()
            self.alert = None
        self.alert_running = False

    def _attention(self, message, *, running):
        """仅在面板线程显示非模态提醒，不打断事件队列或激活游戏窗口。"""
        if self.closing or (running and self.stop.is_set()):
            return
        if self.alert is not None and self.alert_running == running:
            return
        ring = self.alert is None
        self._dismiss()
        popup = self.alert = tk.Toplevel(self.root, bg=RED)
        self.alert_running = running
        popup.withdraw()
        popup.overrideredirect(True)
        popup.attributes("-topmost", True)
        p = self.px
        box = tk.Frame(popup, bg=SURFACE, padx=p(18), pady=p(15))
        box.pack(padx=p(2), pady=p(2))
        title = "请手动检查 · 任务仍在运行" if running else "请手动处理 · 自动操作已停止"
        self._label(box, f"AsuraZero  ·  {title}", 16, RED, True).pack(anchor="w")
        self._label(box, str(message)[:240], 14, TITLE, wraplength=p(335), justify="left").pack(
            anchor="w", pady=(p(10), p(6))
        )
        hint = (
            "如需接管，请先停止助手再切回游戏。"
            if running else "请切回游戏手动处理，确认后再启动助手。"
        )
        self._label(box, hint, 13, MUTED, wraplength=p(335), justify="left").pack(anchor="w")
        row = tk.Frame(box, bg=SURFACE)
        row.pack(fill="x", pady=(p(14), 0))
        if running:
            self._button(row, "停止并手动接管", self.cancel, ON_BLUE, BLUE).pack(side="right")
        self._button(row, "知道了", self._dismiss).pack(side="left")
        popup.update_idletasks()
        x = max(0, popup.winfo_screenwidth() - popup.winfo_reqwidth() - p(20))
        popup.geometry(f"+{x}+{p(24)}")
        # 无边框通知显示时不请求焦点。Tk 映射时会重建外框，映射后再设置
        # WS_EX_NOACTIVATE，避免点击“知道了”导致客户端失焦。
        popup.deiconify()
        popup.update_idletasks()
        user = ctypes.windll.user32
        user.GetAncestor.restype = ctypes.c_void_p
        hwnd = ctypes.c_void_p(user.GetAncestor(ctypes.c_void_p(popup.winfo_id()), 2))
        user.SetWindowLongW(hwnd, -20, user.GetWindowLongW(hwnd, -20) | 0x08000000)
        if ring:
            _sound()

    def _adjust(self, step):
        self.count.set(str(min(MAX_GAMES, max(1, self._amount() + step))))

    def _preview(self, *_):
        if not self.busy and self._amount():
            self.target = self._amount()
            self.completed = 0
            self._progress()

    def _progress(self):
        self.progress_text.configure(text=f"{self.completed} / {self.target}")
        self.bar.delete("all")
        w = self.bar.winfo_width() * min(1, self.completed / self.target)
        self.bar.create_rectangle(0, 0, w, self.bar.winfo_height(), fill=BLUE, outline="")

    def _lock(self, running):
        self.busy = running
        if running:
            self._schedule_drain()
        for item in (
            self.entry,
            *self.mode_buttons,
            *self.level_buttons,
            self.plus,
            self.minus,
            self.mouse,
            self.capture,
            self.open_logs,
            self.go,
        ):
            item.configure(state="disabled" if running else "normal")
        self._refresh_web()
        self.halt.configure(
            state="normal" if running else "disabled", bg=STOP_BG if running else BG
        )

    def start(self):
        if self.busy or self.closing:
            return
        hidden = self.mode.get() == "electron"
        if hidden and not (self.electron and self.electron.ready
                           and not self.electron.closing and not self.electron.filling):
            self._write("请先打开 Electron，等待页面和模型就绪。", "hint")
            return
        web = self.mode.get() == "web"
        if self.connection in ("pending", "filling") or (web and self.connection != "ready"):
            self._write("请先连接独立网页。", "hint")
            return
        games = self._amount()
        if not 1 <= games <= MAX_GAMES:
            self.entry.focus_set()
            self.entry.select_range(0, "end")
            self._write(f"请输入 1 至 {MAX_GAMES} 之间的整数。", "error")
            return
        self._lock(True)
        self._dismiss()
        self.failed = False
        (self.completed, self.target, self.worst) = (0, games, 0.0)
        self._progress()
        for label in (self.latest, self.peak):
            label.configure(text="—", fg=TITLE)
        self.badge.configure(text="●  运行中", fg=GREEN, bg="#153c38")
        mode = "Electron 隐藏" if hidden else "网页版后台" if web else "客户端前台"
        self.clock.configure(text="")
        self.status.configure(text=f"正在检查{mode}…")
        self._write(f"{mode} · 目标 {games} 局，策略「{self.level.get()}」。", "ok")
        self.stop = threading.Event()
        args = (games, self.record.get(), self.stop, self.events, self.random_mouse.get(), self.level.get())
        if hidden:
            self._monitor()
            self.electron.ready = False
            if not self.electron.send("start", games=games, record=self.record.get(),
                                      randomMouse=self.random_mouse.get(), level=self.level.get()):
                self._handle("error", "Electron 连接中断，未能启动。")
                self._handle("finished", None)
        elif web:
            self.web.submit(partial(_worker, show_pointer=self.show_pointer.get()), *args)
        else:
            threading.Thread(target=_worker, args=args, name="task-worker", daemon=False).start()

    def cancel(self):
        self._dismiss()
        if self.busy and (not self.stop.is_set()):
            self.stop.set()
            if self.electron:
                self.electron.send("manual")
            self.halt.configure(state="disabled")
            self.status.configure(text="正在停止…")
            self._write("已请求停止。")

    def close(self):
        if self.busy:
            self.closing = True
            self.cancel()
            return
        if self.web:
            self.web.shutdown()
        if self.electron and self.electron.filling:
            self.electron.cancel_fill()
        if self._drain_id is not None:
            self.root.after_cancel(self._drain_id)
            self._drain_id = None
        # 面板退出时管道关闭，Electron 撤销输入并恢复游戏，允许继续手动操作。
        self.root.destroy()

    def _monitor(self):
        if self.electron:
            self.electron.send("preview", enabled=self.preview_board.get())

    # 事件同时携带连接对象。重新打开 Electron 后，
    # 旧连接的完成或断开消息不能覆盖新任务的状态。
    def _electron_event(self, client, kind, value):
        if client is not self.electron:
            return
        if kind == "state":
            client.epoch = value["epoch"]
            client.ready = value["ready"]
            if not value["hotkey"]:
                self.status.configure(text="Ctrl + Alt + F9 被占用，请释放快捷键并重新打开 Electron。")
            elif client.ready and not self.busy and not self.completed and not client.filling:
                self.status.configure(text="手动进入修罗牌桌后按 F8，或点击「隐藏并开始」。")
            self._refresh_web()
        elif kind == "filled":
            client.filling = False
            self._refresh_web()
            message = ("已填写邮箱和密码，请自行点击「进入游戏」。"
                       if value else "已停止自动填写，请在 Electron 中手动登录。")
            self._write(message)
            if not self.busy:
                self.status.configure(text=message)
        elif kind == "requestStart":
            if value == client.epoch and not client.closing:
                self.start()
        elif kind == "previewClosed":
            self.preview_board.set(False)
        elif kind == "closed":
            self.electron = None
            if self.busy:
                self.failed = True
                self._handle("finished", None)
            self._refresh_web()
            self._write(value, "hint")
            self.status.configure(text=value)
        elif kind in ("returned", "refused"):
            problem = kind == "refused" or value["problem"]
            message = value if kind == "refused" else value["reason"]
            client.ready = False
            self.failed = problem
            self._handle("finished", None)
            self._write(message, "error" if problem else "ok")
            self.status.configure(text=message)
            if problem:
                self._attention(message, running=False)
        elif kind == "error":
            client.ready = False
            self._refresh_web()
            self._handle("error", value)
        elif kind in ("room", "log", "completed", "status", "latency", "clock", "attention", "recovered"):
            self._handle(kind, value)

    # 同一队列承载任务进度、预览和异常。显示一条提示与任务已经终止是两个不同事件。
    def _handle(self, kind, value):
        if kind == "electron":
            self._electron_event(*value)
        elif kind == "clock":
            _, seconds, reserve, urgent, in_reserve = value
            suffix = "" if reserve is None else f" + {reserve}"
            self.clock.configure(text=f"{'长考' if in_reserve else '倒计时'} {seconds}{suffix} 秒",
                                 fg=RED if urgent else BLUE)
        elif kind == "web":
            self.connection, message = value
            if self.connection == "error":
                self.connection = "off"
                self._attention(message, running=self.busy and self.mode.get() == "desktop")
            self._refresh_web()
            if self.mode.get() == "web" and not self.busy:
                self.status.configure(text=message)
            self._write(message, "ok" if self.connection == "ready" else "hint")
        elif kind == "health":
            self.health_pending = False
        elif kind == "room":
            self.room_label.configure(text=f"修罗之战  ·  {value or '房间待识别'}")
        elif kind == "status" and (not self.stop.is_set()):
            self.status.configure(text=str(value))
        elif kind == "log":
            self._write(value)
        elif kind == "attention" and not self.stop.is_set():
            self._write(value, "error")
            self._attention(value, running=True)
        elif kind == "recovered" and self.alert_running:
            self._dismiss()
        elif kind == "completed":
            self.completed = int(value)
            self._progress()
        elif kind == "latency":
            elapsed = float(value)
            if math.isfinite(elapsed):
                if elapsed >= 0:
                    self.worst = max(self.worst, elapsed)
                    for label, seconds in ((self.latest, elapsed), (self.peak, self.worst)):
                        label.configure(text=f"{seconds:.2f} 秒", fg=RED if seconds >= 4 else TITLE)
                    if elapsed >= 4:
                        self._write(f"本次出牌耗时 {elapsed:.2f} 秒，达到或超过 4 秒。", "error")
        elif kind == "error":
            self.failed = True
            self._write(value, "hint" if self.stop.is_set() else "error")
            if not self.stop.is_set():
                self._attention(value, running=False)
        elif kind == "finished":
            if self.alert_running:
                self._dismiss()
            success = not self.failed and self.completed >= self.target
            self._lock(False)
            title = "已完成" if success else "已停止"
            self.badge.configure(text="●  " + title, fg=BLUE, bg=CONTROL)
            msg = f"任务{title}，共完成 {self.completed} 局。"
            self.status.configure(text=msg)
            self._write(msg, "ok" if success else "hint")

    def _schedule_drain(self):
        # 只有空队列、无任务且没有任何连接时才退避。启动和连接时撤销旧的长等待。
        idle = (BACKGROUND and not self.busy and not self.closing and self.electron is None
                and self.connection == "off" and not self.health_pending and self.events.empty())
        delay = IDLE_POLL_MS if idle else POLL_MS
        if self._drain_id is not None:
            if self._drain_ms == delay:
                return
            self.root.after_cancel(self._drain_id)
        self._drain_ms = delay
        self._drain_id = self.root.after(delay, self._drain_due)

    def _drain_due(self):
        self._drain_id = None
        self._drain()

    def _drain(self):
        for _ in range(100):
            try:
                item = self.events.get_nowait()
            except queue.Empty:
                break
            try:
                self._handle(*item)
            except (TypeError, ValueError) as exc:
                self._write(str(exc), "error")
        if self.closing and (not self.busy):
            self.close()
            return
        if (self.web and self.connection == "ready" and not self.busy
                and not self.health_pending and time.monotonic() >= self.health_at):
            self.health_pending = True
            self.health_at = time.monotonic() + 2
            self.web.health()
        self._schedule_drain()


def main():
    if os.name == "nt":
        try:
            ctypes.windll.user32.SetProcessDpiAwarenessContext(ctypes.c_void_p(-4))
        except AttributeError:
            ctypes.windll.user32.SetProcessDPIAware()
    root = tk.Tk()
    try:
        root.iconbitmap(default=str(Path(__file__).resolve().parent / "assets" / "asurazero.ico"))
    except tk.TclError:
        pass  # 图标缺失时沿用系统默认图标，仍可启动面板。
    checking = "--self-check" in sys.argv
    if checking:
        root.withdraw()
    ui = Panel(root)
    if ("--web" in sys.argv or "--electron" in sys.argv) and not checking:
        ui.mode.set("electron" if "--electron" in sys.argv else "web")
        ui._mode_changed()
    if checking:
        try:
            import runner
            import end_text
            import rematch
            import numpy as np
            from room import sample

            assert callable(runner.run)
            assert end_text.button(np.zeros((562, 918, 3), np.uint8)) is None
            assert len(end_text._alphabet()) == 6625
            assert all(image.size for image in rematch._features().values())
            if "--rematch-sample" in sys.argv:
                import cv2
                from window import load, SIZE

                sample_file = Path(sys.argv[sys.argv.index("--rematch-sample") + 1])
                frame = cv2.resize(load(sample_file), SIZE, interpolation=cv2.INTER_LINEAR)
                point = rematch.confirm(frame)
                assert point and abs(point[0] - 366) < 8 and (abs(point[1] - 413) < 8)
            for key in ("table", "finish", "riichi", "bright_return", "end_ok", "win_ok"):
                assert sample(key).size
            assert ui.go.cget("text") == "开始" and (not ui.record.get())
            assert ui.random_mouse.get()
            for kind in ("友人场", "比赛场", None):
                ui._handle("room", kind)
                assert ui.room_label.cget("text").endswith(kind or "房间待识别")
            assert ui.show_pointer.get() and ui.pointer_option.cget("state") == "disabled"
            assert ui.level.get() == ORIGINAL
            assert ui.mode.get() == "desktop"
            ui.mode_buttons[1].invoke()
            assert ui.pointer_option.cget("state") == "normal"
            assert ui.mode.get() == "web" and ui.go.cget("state") == "disabled"
            assert ui.web_button.cget("state") == "normal"
            ui._handle("web", ("ready", "测试"))
            assert ui.go.cget("state") == "normal"
            assert ui.mode_buttons[2].cget("state") == "disabled"
            ui._handle("web", ("off", "测试"))
            ui.mode_buttons[2].invoke()
            assert ui.mode.get() == "electron" and ui.go.cget("state") == "disabled"
            assert ui.pointer_option.cget("text").strip() == "牌桌预览"
            assert ui.web_button.cget("text") == "打开 Electron"
            assert ui.halt.cget("text") == "接管"
            assert ui.account_button.winfo_manager() == "pack"
            assert ui.account_button.cget("state") == "normal"
            ui.mode_buttons[0].invoke()
            assert ui.account_button.winfo_manager() == "pack"
            assert ui.mode.get() == "desktop" and ui.go.cget("state") == "normal"
            assert len(ui.level_buttons) == len(LEVELS) == 5
            soul, daguo = ui.level_buttons[-2:]
            assert daguo.grid_info()["column"] == soul.grid_info()["column"]
            assert daguo.grid_info()["row"] == soul.grid_info()["row"] + 1
            for button, name in zip(ui.level_buttons, LEVELS):
                button.invoke()
                assert ui.level.get() == name
            ui.mouse.invoke()
            assert not ui.random_mouse.get()
            ui._lock(True)
            assert all(b.cget("state") == "disabled" for b in ui.level_buttons)
            assert all(b.cget("state") == "disabled" for b in ui.mode_buttons)
            assert ui.mouse.cget("state") == "disabled"
            ui._lock(False)
            assert ui.mouse.cget("state") == "normal"
            ui._adjust(1)
            ui._handle("completed", 1)
            assert ui.progress_text.cget("text") == "1 / 2"
            ui._handle("latency", 1.25)
            assert ui.latest.cget("text") == "1.25 秒"
            assert root.winfo_ismapped() == 0
        except Exception:
            import traceback

            path = Path(sys.executable if getattr(sys, "frozen", False) else __file__).parent
            (path / "self-check-error.log").write_text(traceback.format_exc(), encoding="utf-8")
            raise SystemExit(1)
        finally:
            root.destroy()
        return
    root.mainloop()


if __name__ == "__main__":
    main()
