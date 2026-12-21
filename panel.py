"""修罗助手。后台任务只经消息队列更新界面。"""

import ctypes
import math
import os
from pathlib import Path
import queue
import sys
import threading
import time
import tkinter as tk
from tkinter import ttk
from strategy import LEVELS, ORIGINAL

BG = "#f3f6fa"
WHITE = "#ffffff"
NAVY = "#152b45"
TEXT = "#30445c"
MUTED = "#647890"
LINE = "#dce4ef"
BLUE = "#0875df"
LIGHT = "#eaf4ff"
GREEN = "#087e69"
RED = "#ba3849"
MAX_GAMES = 99
APP_TITLE = "修罗助手"


def _worker(games, record, stop, events, random_mouse, level):

    def emit(kind, value):
        events.put((kind, value))

    try:
        from runner import run

        if not stop.is_set():
            run(games, record, stop, emit, random_mouse=random_mouse, level=level)
    except Exception as exc:
        emit("error", str(exc) or type(exc).__name__)
    finally:
        emit("finished", None)


class Panel:
    def __init__(self, root):
        self.root = root
        root.title(APP_TITLE)
        root.configure(bg=BG)
        (sw, sh) = (root.winfo_screenwidth(), root.winfo_screenheight())
        self.scale = min(root.winfo_fpixels("1i") / 96, (sw - 48) / 884, (sh - 100) / 656)
        p = self.px
        self.pad = p(20)
        self.events = queue.Queue()
        self.stop = threading.Event()
        self.busy = self.closing = self.failed = False
        self.target = 1
        self.completed = 0
        self.worst = 0.0
        self.count = tk.StringVar(value="1")
        self.record = tk.BooleanVar(value=False)
        self.random_mouse = tk.BooleanVar(value=True)
        self.level = tk.StringVar(value=ORIGINAL)
        self._header()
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
        self._write("请先在比赛场手动匹配「修罗之战」，再点击「开始」。")
        self._write("运行期间请保持雀魂窗口在前台。", "hint")
        root.update_idletasks()
        width = max(p(884), root.winfo_reqwidth())
        height = max(p(656), root.winfo_reqheight())
        root.minsize(width, height)
        root.geometry(
            f"{width}x{height}+{max(0, (sw - width) // 2)}+{max(0, (sh - height) // 2 - 24)}"
        )
        root.protocol("WM_DELETE_WINDOW", self.close)
        root.bind("<F12>", lambda _: self.cancel())
        root.bind("<Escape>", lambda _: self.cancel())
        root.after(80, self._drain)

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

    def _button(self, parent, text, command, color=BLUE, bg=LIGHT, size=14):
        return tk.Button(
            parent,
            text=text,
            command=command,
            fg=color,
            bg=bg,
            activeforeground=color,
            activebackground="#0759b8" if bg == BLUE else "#ddeafa",
            font=self.font(size, True),
            disabledforeground="#99a7b7",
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
            bg=WHITE,
            highlightbackground=LINE,
            highlightthickness=1,
            padx=self.pad,
            pady=self.pad,
        )

    def _line(self, parent, gap=16):
        tk.Frame(parent, bg=LINE, height=1).pack(fill="x", pady=self.px(gap))

    def _header(self):
        p = self.px
        bar = tk.Frame(self.root, bg=WHITE, padx=p(23), pady=p(16))
        bar.pack(fill="x")
        mark = tk.Canvas(bar, bg=WHITE, highlightthickness=0, width=p(39), height=p(42))
        mark.pack(side="left", padx=(0, p(10)))
        for x, y, fill, line in ((6, 6, BLUE, BLUE), (2, 2, LIGHT, BLUE)):
            mark.create_rectangle(
                p(x), p(y), p(x + 27), p(y + 34), fill=fill, outline=line, width=p(1.5)
            )
        mark.create_text(p(15.5), p(18), text="中", fill=BLUE, font=self.font(21, True))
        self._label(bar, APP_TITLE, 21, NAVY, True).pack(side="left")
        self.badge = self._label(bar, "●  待机", 13, BLUE, True)
        self.badge.configure(bg=LIGHT, padx=p(13), pady=p(5))
        self.badge.pack(side="right")
        tk.Frame(self.root, bg=LINE, height=1).pack(fill="x")

    def _footer(self):
        row = tk.Frame(self.root, bg=BG)
        row.pack(side="bottom", fill="x", padx=self.pad, pady=(0, self.px(16)))
        key = self._label(row, "F12", 12, TEXT, True)
        key.configure(
            bg=WHITE,
            padx=self.px(7),
            pady=self.px(2),
            highlightbackground=LINE,
            highlightthickness=1,
        )
        key.pack(side="left")
        self._label(row, "立即停止    ·    切换到其他窗口也会停止", 13, MUTED).pack(
            side="left", padx=self.px(8)
        )
        self._label(row, "无法确认画面时停止操作", 13, MUTED).pack(side="right")

    def _settings(self, box):
        p = self.px
        self._label(box, "任务设置", 17, NAVY, True).pack(anchor="w")
        self._label(box, "修罗之战  ·  比赛场手动匹配首局", 13, MUTED).pack(
            anchor="w", pady=(p(5), p(12))
        )
        self._label(box, "打牌策略", 14, NAVY, True).pack(anchor="w")
        mode = tk.Frame(box, bg=LIGHT)
        mode.pack(fill="x", pady=(p(6), p(4)))
        self.level_buttons = []
        for name in LEVELS:
            button = tk.Radiobutton(
                mode,
                text=name,
                value=name,
                variable=self.level,
                indicatoron=False,
                bg=LIGHT,
                fg=NAVY,
                selectcolor="#a9d6ff",
                activebackground="#cde7ff",
                bd=0,
                highlightthickness=0,
                pady=p(6),
                font=self.font(14, True),
                cursor="hand2",
            )
            button.pack(side="left", fill="x", expand=True)
            self.level_buttons.append(button)
        hint = self._label(box, "", 12, MUTED)
        hint.pack(anchor="w", pady=(0, p(12)))

        def describe(*_):
            hint.configure(
                text=(
                    "原版策略 · 门清立直",
                    "进阶策略 · 比较有效进张",
                    "高级策略 · 攻守判断与吃碰杠",
                )[LEVELS.index(self.level.get())]
            )

        self.level.trace_add("write", describe)
        describe()
        self._label(box, "目标局数", 14, NAVY, True).pack(anchor="w")
        counter = tk.Frame(box, bg=WHITE, highlightthickness=1, highlightbackground=LINE)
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
            fg=NAVY,
            disabledbackground=BG,
            highlightthickness=0,
            bd=0,
            relief="flat",
        )
        self.entry.pack(side="left", fill="both", expand=True)
        self.entry.bind("<Return>", lambda event: self.start())
        self._label(box, "包含首局，达到目标后自动停止", 13, MUTED).pack(anchor="w")
        self._line(box)
        options = {
            "bg": WHITE,
            "fg": TEXT,
            "activebackground": WHITE,
            "font": self.font(14),
            "bd": 0,
            "padx": 0,
            "pady": 0,
            "highlightthickness": 0,
            "cursor": "hand2",
        }
        self.mouse = tk.Checkbutton(
            box, text=" 随机鼠标操作", variable=self.random_mouse, **options
        )
        self.mouse.pack(anchor="w")
        self._label(box, "随机落点、点击时间和移动弧线", 12, MUTED).pack(
            anchor="w", pady=(p(5), p(12))
        )
        self.capture = tk.Checkbutton(box, text=" 保存调试截图", variable=self.record, **options)
        self.capture.pack(anchor="w")
        self._label(box, "截图保存在本地，可能包含昵称", 12, MUTED).pack(
            anchor="w", pady=(p(5), p(18))
        )
        buttons = tk.Frame(box, bg=WHITE)
        buttons.pack(side="bottom", fill="x")
        self.halt = self._button(buttons, "停止", self.cancel, RED, "#fcebee", 15)
        self.halt.pack(side="right", ipadx=p(8), ipady=p(6))
        self.go = self._button(buttons, "开始", self.start, WHITE, BLUE, 15)
        self.go.pack(side="left", expand=True, fill="x", ipady=p(6), padx=(0, p(8)))

    def _details(self, box):
        p = self.px
        self._label(box, "本次进度", 17, NAVY, True).pack(anchor="w")
        stats = tk.Frame(box, bg=WHITE)
        stats.pack(fill="x", pady=(p(17), p(11)))
        values = []
        for i, (label, initial) in enumerate(
            [("已完成 / 目标", "0 / 1"), ("最近出牌", "—"), ("最慢出牌", "—")]
        ):
            stats.grid_columnconfigure(i, weight=1, uniform="stat")
            heading = self._label(stats, label, 13, MUTED)
            heading.grid(row=0, column=i, sticky="w")
            val = self._label(stats, initial, 23, BLUE if i == 0 else NAVY, True)
            val.grid(row=1, column=i, sticky="w", pady=(p(3), 0))
            values.append(val)
        (self.progress_text, self.latest, self.peak) = values
        self.bar = tk.Canvas(box, bg="#e8eff7", height=p(5), highlightthickness=0)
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
        line = tk.Frame(box, bg=WHITE)
        line.pack(fill="x")
        self._label(line, "运行日志", 16, NAVY, True).pack(side="left")
        self.open_logs = self._button(line, "打开日志目录", self._open, BLUE, WHITE, 13)
        self.open_logs.pack(side="right")
        area = tk.Frame(box, bg=WHITE)
        area.pack(fill="both", expand=True, pady=(p(8), 0))
        scroll = ttk.Scrollbar(area, orient="vertical")
        self.log = tk.Text(
            area,
            wrap="char",
            state="disabled",
            bd=0,
            bg=WHITE,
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
        self.log.tag_configure("time", foreground="#7388a2", font=("Consolas", -p(13)))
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
        for item in (
            self.entry,
            *self.level_buttons,
            self.plus,
            self.minus,
            self.mouse,
            self.capture,
            self.open_logs,
            self.go,
        ):
            item.configure(state="disabled" if running else "normal")
        self.go.configure(bg=BG if running else BLUE)
        self.halt.configure(
            state="normal" if running else "disabled", bg="#fcebee" if running else BG
        )

    def start(self):
        if self.busy or self.closing:
            return
        games = self._amount()
        if not 1 <= games <= MAX_GAMES:
            self.entry.focus_set()
            self.entry.select_range(0, "end")
            self._write(f"请输入 1 至 {MAX_GAMES} 之间的整数。", "error")
            return
        self._lock(True)
        self.failed = False
        (self.completed, self.target, self.worst) = (0, games, 0.0)
        self._progress()
        for label in (self.latest, self.peak):
            label.configure(text="—", fg=NAVY)
        self.badge.configure(text="●  运行中", fg=GREEN, bg="#e2f6ef")
        self.status.configure(text="正在检查雀魂窗口…")
        self._write(f"任务已开始，目标 {games} 局，策略「{self.level.get()}」。", "ok")
        self.stop = threading.Event()
        threading.Thread(
            target=_worker,
            args=(
                games,
                self.record.get(),
                self.stop,
                self.events,
                self.random_mouse.get(),
                self.level.get(),
            ),
            name="task-worker",
            daemon=False,
        ).start()

    def cancel(self):
        if self.busy and (not self.stop.is_set()):
            self.stop.set()
            self.halt.configure(state="disabled")
            self.status.configure(text="正在停止…")
            self._write("已请求停止。")

    def close(self):
        if self.busy:
            self.closing = True
            self.cancel()
            return
        self.root.destroy()

    def _handle(self, kind, value):
        if kind == "status" and (not self.stop.is_set()):
            self.status.configure(text=str(value))
        elif kind == "log":
            self._write(value)
        elif kind == "completed":
            self.completed = int(value)
            self._progress()
        elif kind == "latency":
            elapsed = float(value)
            if math.isfinite(elapsed):
                if elapsed >= 0:
                    self.worst = max(self.worst, elapsed)
                    for label, seconds in ((self.latest, elapsed), (self.peak, self.worst)):
                        label.configure(text=f"{seconds:.2f} 秒", fg=RED if seconds >= 4 else NAVY)
                    if elapsed >= 4:
                        self._write(f"本次出牌耗时 {elapsed:.2f} 秒，达到或超过 4 秒。", "error")
        elif kind == "error":
            self.failed = True
            self._write(value, "hint" if self.stop.is_set() else "error")
        elif kind == "finished":
            success = not self.failed and self.completed >= self.target
            self._lock(False)
            title = "已完成" if success else "已停止"
            self.badge.configure(text="●  " + title, fg=BLUE, bg=LIGHT)
            msg = f"任务{title}，共完成 {self.completed} 局。"
            self.status.configure(text=msg)
            self._write(msg, "ok" if success else "hint")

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
            self.root.destroy()
            return
        self.root.after(80, self._drain)


def main():
    if os.name == "nt":
        try:
            ctypes.windll.user32.SetProcessDpiAwarenessContext(ctypes.c_void_p(-4))
        except AttributeError:
            ctypes.windll.user32.SetProcessDPIAware()
    root = tk.Tk()
    checking = "--self-check" in sys.argv
    if checking:
        root.withdraw()
    ui = Panel(root)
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
            assert ui.level.get() == ORIGINAL
            for button, name in zip(ui.level_buttons, LEVELS):
                button.invoke()
                assert ui.level.get() == name
            ui.mouse.invoke()
            assert not ui.random_mouse.get()
            ui._lock(True)
            assert all(b.cget("state") == "disabled" for b in ui.level_buttons)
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
