"""用已锁定的 Python 环境和 Electron 发行文件生成 Windows x64 安装包。"""

import argparse
import base64
import hashlib
from importlib.metadata import distribution
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
from urllib.request import urlretrieve


ROOT = Path(__file__).resolve().parents[1]
DEPS = {
    "ChineseSimplified.isl": (
        "https://raw.githubusercontent.com/jrsoftware/issrc/is-6_7_4/Files/Languages/Unofficial/ChineseSimplified.isl",
        "7d544b9bb1d142cfa11f2e5d3cc8abe2e55f8e066c5124e3772675aa236e1278"),
    "vc_redist.x64.exe": ("https://aka.ms/vs/17/release/vc_redist.x64.exe",
                          "cc0ff0eb1dc3f5188ae6300faef32bf5beeba4bdd6e8e445a9184072096b713b"),
}


def dependencies(folder):
    folder.mkdir(parents=True, exist_ok=True)
    for name, (url, expected) in DEPS.items():
        target = folder / name
        if not target.exists():
            urlretrieve(url, target)
        if hashlib.sha256(target.read_bytes()).hexdigest() != expected:
            raise ValueError(f"请核对来源、版本和签名后更新校验值：{target}")


def copy(src, dest):
    dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(src, dest)


def bundle_python(dest):
    if sys.version_info[:2] != (3, 10) or sys.maxsize <= 2**32 or sys.prefix == sys.base_prefix:
        raise RuntimeError("请使用项目的 Python 3.10 x64 虚拟环境")
    base = Path(sys.base_prefix)
    for name in ("python.exe", "pythonw.exe", "LICENSE.txt", "python310.dll", "python3.dll",
                 "vcruntime140.dll", "vcruntime140_1.dll"):
        copy(base / name, dest / name)
    if (base / "vcruntime140_threads.dll").exists():
        copy(base / "vcruntime140_threads.dll", dest / "vcruntime140_threads.dll")
    for name in ("DLLs", "Lib", "tcl"):
        shutil.copytree(base / name, dest / name, ignore=shutil.ignore_patterns(
            "__pycache__", "*.pyc", "*.whl", "site-packages", "idlelib", "turtledemo"))
    # 只收录锁定依赖的 wheel 清单文件，排除脚本、缓存及本机安装记录。
    site = Path(sys.prefix) / "Lib/site-packages"
    for line in (ROOT / "requirements.txt").read_text().splitlines():
        package, version = line.split("==")
        dist = distribution(package)
        if dist.version != version or not dist.files:
            raise ValueError(line)
        for item in dist.files:
            if not item.hash or ".." in item.parts or "__pycache__" in item.parts or item.suffix == ".pyc":
                continue
            if item.name in {
                    "direct_url.json", "uv_cache.json", "uv_build.json", "INSTALLER", "REQUESTED"}:
                continue
            src = Path(item.locate()).resolve()
            relative = src.relative_to(site.resolve())
            digest = hashlib.new(item.hash.mode, src.read_bytes()).digest()
            if base64.urlsafe_b64encode(digest).rstrip(b"=").decode() != item.hash.value:
                raise ValueError(f"依赖文件有修改：{src}")
            copy(src, dest / "Lib/site-packages" / relative)
    # 仅从安装目录导入模块，同时让 site 处理 pywin32 的 .pth。
    (dest / "python310._pth").write_text(".\nDLLs\nLib\n..\nimport site\n", encoding="ascii")


def bundle_app(dest, electron_version):
    files = subprocess.check_output(["git", "ls-files", "-z"], cwd=ROOT).decode().split("\0")
    for name in filter(None, files):
        path = Path(name)
        if (path.parts[0] in {"models", "samples", "electron"} or
                (len(path.parts) == 1 and path.suffix in {".py", ".pyw"} and
                 name not in {"fixtures_trial.py", "benchmark.py"}) or name == "assets/asurazero.ico"):
            copy(ROOT / path, dest / path)
    for name in ("run.cmd", "run_classic.cmd", "run_previous_vision.cmd", "observe.cmd"):
        data = (ROOT / name).read_bytes().replace(b".venv\\Scripts", b"python")
        (dest / name).write_bytes(data.replace(b"-X utf8", b"-B -X utf8"))
    runtime = ROOT / "electron/runtime"
    if not runtime.is_dir():
        runtime = ROOT / "electron/node_modules/electron/dist"
    if (runtime / "version").read_text().strip() != electron_version:
        raise ValueError("Electron 版本不匹配")
    for path in runtime.iterdir():
        if path.suffix in {".pak", ".dll", ".bin", ".dat"} or path.name in {
                "LICENSE", "LICENSES.chromium.html", "version", "electron.exe", "vk_swiftshader_icd.json"}:
            copy(path, dest / "electron/runtime" / path.name)
    for path in (runtime / "locales").glob("*.pak"):
        copy(path, dest / "electron/runtime/locales" / path.name)
    copy(runtime / "resources/default_app.asar", dest / "electron/runtime/resources/default_app.asar")


def bundle_decision(dest):
    """每次从待发布源码重新构建。只复制 release DLL，不打包开发机的缓存或工具链。"""
    env = dict(os.environ, CARGO_BUILD_JOBS="2")
    local = ROOT / "out/rust/bin"
    cargo = "cargo"
    if (local / "cargo.exe").exists():
        cargo = str(local / "cargo.exe")
        env.update(PATH=str(local) + os.pathsep + env.get("PATH", ""), CARGO_HOME=str(ROOT / "out/cargo"))
    with TemporaryDirectory() as td:
        for folder, lib in (("native", "asura_tiles.dll"), ("native/vision", "asura_vision.dll")):
            subprocess.run([cargo, "build", "--manifest-path", f"{folder}/Cargo.toml", "--release",
                            "--locked", "--offline", "--target-dir", td], env=env, cwd=ROOT, check=True)
            copy(Path(td) / "release" / lib, dest / folder / "target/release" / lib)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--iscc", default="ISCC.exe")
    parser.add_argument("--deps", type=Path, default=ROOT / "build/deps")
    args = parser.parse_args()
    package = json.loads((ROOT / "electron/package.json").read_text())
    deps = args.deps.resolve()
    dependencies(deps)
    output = ROOT / "dist"
    output.mkdir(exist_ok=True)
    with TemporaryDirectory(dir=output) as folder:
        dest = Path(folder)
        bundle_app(dest, package["dependencies"]["electron"])
        bundle_decision(dest)
        bundle_python(dest / "python")
        env = dict(os.environ, OPENCV_OPENCL_RUNTIME="disabled", ASURA_RUST_TILES="1",
                   ASURA_DAGUO_FAST="1", ASURA_RUST_DECISION="1", ASURA_DECISION_WORKER="0",
                   ASURA_BACKGROUND="1")
        subprocess.run([dest / "python/python.exe", "-B", "-X", "utf8", "-c",
                        "import vision_native as v; raise SystemExit(v.COUNTER is None)"],
                       cwd=dest, env=env, check=True, timeout=15)
        subprocess.run([dest / "python/python.exe", "-B", "-X", "utf8", "decision_process.py"],
                       cwd=dest, env=env, check=True, timeout=15)
        # 安装包必须能用随包解释器运行模型和编码器，不能因静默回退而误判通过。
        subprocess.run([dest / "python/python.exe", "-B", "-X", "utf8", "-c",
                        "import mortal_model, mortal_prediction; "
                        "raise SystemExit(mortal_model.session() is None or "
                        "mortal_prediction.encoder() is None)"],
                       cwd=dest, env=env, check=True, timeout=20)
        subprocess.run([dest / "python/python.exe", "-B", "-X", "utf8", "panel.py", "--self-check"],
                       cwd=dest, env=env, check=True)
        for path in dest.rglob("*"):
            if path.name in {"out", "state", ".git", "__pycache__"} or path.suffix in {".log", ".pyc"}:
                raise ValueError(f"打包目录含运行数据：{path}")
        subprocess.run([args.iscc, "/Qp", f"/O{output}", f"/DDeps={deps}", f"/DPayload={dest}",
                        f"/DVersion={package['version']}", ROOT / "installer/windows.iss"], check=True)


if __name__ == "__main__":
    main()
