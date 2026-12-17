"""Rebuild colab.ipynb from the local lab4 sources using only Python's standard library."""
import base64
import io
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

ROOT = Path(__file__).resolve().parent
FILES = (
    "CMakeLists.txt",
    "include/lab4/conv.hpp",
    "include/lab4/gpu.hpp",
    "src/conv.cpp",
    "src/gpu.cu",
    "student/direct_conv.cu",
    "tests/test_conv.cpp",
    "bench/bench_conv.cpp",
    "tools/device_info.cu",
    "tools/host_selfcheck.cpp",
    "tools/report.py",
    "REPORT.md",
    "DEFENCE.md",
)


def payload():
    archive = io.BytesIO()
    with ZipFile(archive, "w") as bundle:
        for name in FILES:
            # Fixed timestamps keep the notebook identical for unchanged sources.
            bundle.writestr(ZipInfo(name), (ROOT / name).read_bytes(), ZIP_DEFLATED)
    return base64.b64encode(archive.getvalue()).decode("ascii")


def build_notebook():
    cells = []

    def cell(text, kind="code", hidden=False):
        data = dict(cell_type=kind, id=f"lab4-{len(cells)}", metadata={},
                    source=text.strip().splitlines(keepends=True))
        if kind == "code":
            compile(text, data["id"], "exec")
            data.update(outputs=[], execution_count=None)
        if hidden:
            data["metadata"]["jupyter"] = {"source_hidden": True}
        cells.append(data)

    def md(text):
        cell(text, "markdown")

    md("""# Лабораторная № 4 · Свёртка на NVIDIA GPU
В VS Code выберите **Select Kernel → Colab → New Colab Server** с GPU и нажмите **Run All**.
Исходники уже встроены. После их изменения закройте ноутбук, выполните
`python3 lab4/make_notebook.py` из корня репозитория и откройте ноутбук заново.
Скачайте архив результатов до отключения сервера.""")

    md("## 1. Распаковка встроенных исходников в отдельный каталог Colab")
    cell('''
import base64
import io
import os
import tempfile
from pathlib import Path
from zipfile import ZipFile

root = Path(tempfile.mkdtemp(prefix="lab4-", dir="/content"))
with ZipFile(io.BytesIO(base64.b64decode("PAYLOAD"))) as bundle:
    bundle.extractall(root)
os.chdir(root)
print("Рабочий каталог", root)
'''.replace("PAYLOAD", payload()), hidden=True)

    md("## 2. Проверка GPU и компилятора")
    cell(r'''
import re
import shutil
import subprocess
import sys

def run(*args, log=None):
    proc = subprocess.run(args, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    print(proc.stdout, end="")
    if log:
        Path(log).write_text(proc.stdout)
    proc.check_returncode()
    return proc.stdout

if not shutil.which("nvidia-smi") or not shutil.which("nvcc"):
    raise RuntimeError("Выберите сервер с NVIDIA GPU и CUDA Toolkit")
run("nvidia-smi")
toolkit = run("nvcc", "--version")
cuda_major = re.search(r"release (\d+)", toolkit).group(1)
run("g++", "--version")
Path("results").mkdir(exist_ok=True)
''')

    md("""## 3. Зависимости и сборка Release
Недостающие пакеты устанавливаются в текущую сессию. Для cuDNN сначала проверяются системные файлы и пакеты Python. При отсутствии обоих вариантов загрузка cuDNN может занять несколько минут.""")
    cell(r'''
def pip_install(*packages):
    run(sys.executable, "-m", "pip", "install", "-q", *packages)

if not shutil.which("cmake") or tuple(map(int, run("cmake", "--version").split()[2].split(".")[:2])) < (3, 24):
    pip_install("cmake>=3.24,<4")
if not Path("/usr/include/gtest/gtest.h").exists():
    run("apt-get", "update", "-qq")
    run("apt-get", "install", "-y", "libgtest-dev")

def python_cudnn():
    for directory in sys.path:
        base = Path(directory) / "nvidia/cudnn"
        if (base / "include/cudnn.h").exists() and (base / "lib/libcudnn.so.9").exists():
            return base.resolve()

options = []
headers = any(Path(d, "cudnn.h").exists() for d in
              ["/usr/include", "/usr/include/x86_64-linux-gnu", "/usr/local/cuda/include"])
system_lib = any(Path(d, "libcudnn.so").exists() for d in
                 ["/usr/lib/x86_64-linux-gnu", "/usr/local/cuda/lib64"])
if not (headers and system_lib):
    if not python_cudnn():
        pip_install(f"nvidia-cudnn-cu{cuda_major}>=9,<10")
    base = python_cudnn()
    if not base:
        raise RuntimeError("Проверьте пути к cudnn.h и libcudnn.so.9 в среде Colab")
    options = [f"-DCUDNN_INCLUDE_DIR={base}/include", f"-DCUDNN_LIBRARY={base}/lib/libcudnn.so.9"]
    os.environ["LD_LIBRARY_PATH"] = str(base / "lib") + ":" + os.getenv("LD_LIBRARY_PATH", "")

run("cmake", "--fresh", "-S", ".", "-B", "build", "-DCMAKE_BUILD_TYPE=Release",
    "-DCMAKE_CUDA_ARCHITECTURES=native", *options)
run("cmake", "--build", "build", "-j", "2")
run("./build/device_info", log="results/device_info.txt")
''')

    md("""## 4. Проверка CPU и cuDNN
Сначала сверяем библиотеку с CPU на малых входах. Отдельный CSV содержит только время cuDNN для диагностики.""")
    cell(r'''
run("./build/test_conv", "--gtest_filter=Host.*:Reference.*")
run("./build/bench_conv", "--reference-only")
''')

    md("""## 5. Все тесты и итоговый эксперимент
При ошибке тестов выполнение ячейки остановится. Для итоговой таблицы обе реализации измеряются в одном запуске.""")
    cell(r'''
run("ctest", "--test-dir", "build", "--output-on-failure", "--no-tests=error",
    log="results/tests.txt")
run("./build/bench_conv", "--warmup", "3", "--repeats", "10",
    "--threads", "256", "--csv", "results/timings.csv")
print(Path("results/timings.csv").read_text())
''')

    md("""## 6. Отчёт и выгрузка
В панели Colab обновите список файлов и скачайте **lab4-results.zip** по пути из последней ячейки.
В архиве находятся заполненный REPORT.md, результаты, DEFENCE.md и исходник на момент запуска.
Распакуйте архив отдельно, чтобы сохранить локальные правки.""")
    cell(r'''
from IPython.display import Image, display
from importlib.util import find_spec

if find_spec("matplotlib") is None:
    pip_install("matplotlib")
run(sys.executable, "tools/report.py")
for filename in ["timings.png", "ratio.png"]:
    display(Image(filename=f"results/{filename}", width=760))
print("Скачайте архив", root / "lab4-results.zip")
''')

    return {
        "cells": cells,
        "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}},
        "nbformat": 4,
        "nbformat_minor": 5,
    }


if __name__ == "__main__":
    target = ROOT / "colab.ipynb"
    target.write_text(json.dumps(build_notebook(), ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(f"Создан {target} ({len(FILES)} файлов в архиве)")
