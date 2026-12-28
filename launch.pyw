"""双击启动面板时不创建控制台，运行日志仍写入 out。"""

import ctypes
import os
from pathlib import Path
import sys
import traceback

# 从快捷方式启动时工作目录可能不在仓库中。先定位项目，再加载面板与相对路径资源。
base = Path(__file__).resolve().parent
os.chdir(base)
os.environ["OPENCV_OPENCL_RUNTIME"] = "disabled"
os.environ["PYTHONUTF8"] = "1"
# pythonw 没有控制台流，依赖库仍可能调用 write/flush。
if sys.stdout is None:
    sys.stdout = open(os.devnull, "w", encoding="utf-8")
if sys.stderr is None:
    sys.stderr = open(os.devnull, "w", encoding="utf-8")
try:
    from panel import main

    main()
except Exception:
    folder = base / "out"
    folder.mkdir(exist_ok=True)
    (folder / "startup-error.log").write_text(traceback.format_exc(), encoding="utf-8")
    ctypes.windll.user32.MessageBoxW(None, "启动失败，请查看 out 目录下的 startup-error.log。", "修罗助手", 16)
    raise SystemExit(1)
