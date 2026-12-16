"""Rebuild the self-contained Colab notebook. Run from WSL before opening it."""
import base64
import io
import json
from pathlib import Path
from zipfile import ZipFile, ZipInfo, ZIP_DEFLATED

root = Path(__file__).resolve().parent
cells = []

def cell(text, kind='code'):
    data = dict(cell_type=kind, id=f'lab3-{len(cells)}', metadata={},
                source=text.strip().splitlines(True))
    if kind == 'code':
        data.update(outputs=[], execution_count=None)
    cells.append(data)

def title(text):
    cell(text, 'markdown')

archive = io.BytesIO()
with ZipFile(archive, 'w') as bundle:
    for pattern in ['NVIDIA/CMakeLists.txt', 'NVIDIA/gtest/CMakeLists.txt',
                    'NVIDIA/gtest/*.cu', 'NVIDIA/gtest/*.h', 'NVIDIA/include/*.hpp',
                    'NVIDIA/bench/*.cu', 'NVIDIA/tools/*.cpp', 'NVIDIA/tools/*.cu',
                    'scripts/*.py', 'scripts/*.sh', 'NVIDIA/task/TASK.md', 'README.md']:
        for p in sorted((root / 'src').glob(pattern)):
            bundle.writestr(ZipInfo(str(p.relative_to(root))), p.read_bytes(), ZIP_DEFLATED)
    for name in ['REPORT.md', 'analyze.py', 'make_notebook.py']:
        bundle.writestr(ZipInfo(name), (root / name).read_bytes(), ZIP_DEFLATED)
payload = base64.b64encode(archive.getvalue()).decode()

title("""# ЛР3 · Матричное умножение на GPU
Выберите ядро Colab с GPU и выполните все ячейки сверху вниз. Каждая полная серия
получит отдельный каталог. После изменения исходников обновите ноутбук в WSL командой
`python3 lab3/make_notebook.py` из корня проекта. Сохраните предыдущие результаты до обновления.""")
title('## 1. Проверка среды и зависимости')
cell('''import base64, io, os, shutil, subprocess, sys, tempfile, zipfile
from pathlib import Path

def run(*args, log=None):
    p = subprocess.run(args, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    if log is not None:
        log.write_text(p.stdout)
    print(p.stdout if len(p.stdout)<2200 else p.stdout[-2200:])
    p.check_returncode()
    return p.stdout.strip()

run("nvidia-smi")
run("nvcc", "--version")
run("apt-get", "update", "-qq")
run("apt-get", "install", "-y", "-qq", "build-essential", "cmake", "libopenblas-dev", "libgtest-dev")
if not __import__("importlib.util").util.find_spec("matplotlib"):
    run(sys.executable, "-m", "pip", "install", "matplotlib")
os.environ.update(OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
''')
title('## 2. Распаковка встроенной копии исходников')
cell('''work = Path(tempfile.mkdtemp(prefix="lab3-", dir="/content"))
out = work / "results"
out.mkdir(exist_ok=True)
payload = "PAYLOAD"
with zipfile.ZipFile(io.BytesIO(base64.b64decode(payload))) as z:
    z.extractall(work)
os.chdir(work / "src/NVIDIA")
print(work)
'''.replace('PAYLOAD',payload))
title('## 3. Архитектура и сборка Release')
cell('''run("nvcc", "-std=c++17", "tools/device_info.cu", "-o", "device_info")
run("./device_info", log=out/"device.txt")
arch = run("./device_info", "--arch")
assert arch.isdigit()
config = ["cmake","-S",".","-B","build","-DCMAKE_BUILD_TYPE=Release",
          "-DCMAKE_CUDA_ARCHITECTURES="+arch,"-DBLA_VENDOR=OpenBLAS",
          "-DLAB3_ENABLE_WMMA=OFF","-DLAB3_PTXAS_VERBOSE=ON"]
(out/"command.txt").write_text(" ".join(config)+"\\ncmake --build build -j2\\n")
run(*config, log=out/"configure.log")
run("cmake", "--build", "build", "--clean-first", "-j2", log=out/"registers.log")
run("nvcc","-std=c++17","-arch=sm_"+arch,"-Iinclude","-Igtest",
    "--ptx","tools/emit_code.cu","-o",out/"student.ptx")
''')
title('## 4. Эталоны и три реализации')
cell('''run("ctest","--test-dir","build","-V","--output-on-failure",log=out/"tests.log")
bench = Path.cwd()/"build/bench/bench_matmul"
extra = Path(tempfile.mkdtemp(dir=work))/"asymmetric.csv"
for t in (8,16,32):
    for rm in (1,2,4):
        for rn in (1,2,4):
            if rm != rn:
                run(bench,"--impl","registers","--m","37","--n","67","--k","21",
                    "--alpha","0.5","--beta","-0.25","--tile",str(t),"--reg-m",str(rm),
                    "--reg-n",str(rn),"--warmup","1","--repeats","1","--csv",extra)
shutil.copy(extra,out/"asymmetric.csv")
''')
title('## 5. Серия core и дополнительные измерения 1×1 при T=16')
cell('''series = Path(tempfile.mkdtemp(dir=work))/"core"
run("bash","../scripts/run_experiments.sh","core",bench,series,log=out/"series.log")
for n in ("256","512","1024","2048"):
    run(bench,"--impl","registers","--m",n,"--n",n,"--k",n,"--tile","16",
        "--reg-m","1","--reg-n","1","--csv",series/"raw.csv")
run(sys.executable,"../scripts/summarize.py",series/"raw.csv","--output",series/"summary.csv")
run(sys.executable,"../scripts/plot_results.py",series/"summary.csv","--out",series/"plots")
shutil.copytree(series,out,dirs_exist_ok=True)
''')
title('## 6. Анализ и сохранение результатов')
cell('''from IPython.display import display, Image, Markdown
run(sys.executable,work/"analyze.py","--update-report")
display(Markdown((out/"analysis.md").read_text()))
for chart in ("time","throughput"):
    display(Image(filename=str(out/"plots"/(chart+".png"))))
export = work/"submission"
export.mkdir(exist_ok=True)
for name in ("REPORT.md","analyze.py","make_notebook.py"):
    shutil.copy(work/name,export/name)
shutil.copytree(out,export/"results",dirs_exist_ok=True)
shutil.copytree(work/"src/NVIDIA",export/"src/NVIDIA",ignore=shutil.ignore_patterns("build","device_info"),dirs_exist_ok=True)
shutil.copytree(work/"src/scripts",export/"src/scripts",dirs_exist_ok=True)
shutil.copy(work/"src/README.md",export/"src/README.md")
archive = shutil.make_archive(str(work)+"-results","zip",export)
print("Скачайте архив до отключения Colab:",archive)
''')
title("""## 7. Скачать архив до отключения Colab
Выполните эту ячейку, пока работает та же сессия. Дождитесь окончания загрузки.
Если VS Code не открывает диалог скачивания, в проводнике сервера Colab выберите
напечатанный ZIP в /content и нажмите **Download**.""")
cell('''from pathlib import Path
from zipfile import ZipFile
from google.colab import files

def download_results():
    if globals().get("archive"):
        path = Path(archive)
    else:
        matches = list(Path("/content").glob("lab3-*-results.zip"))
        if len(matches) != 1:
            raise RuntimeError("Укажите archive с путём к нужному ZIP или выполните этапы 1–6.")
        path = matches[0]
    if not path.is_file():
        raise FileNotFoundError(f"{path} недоступен. Если сессия сменилась, повторите этапы 1–6.")
    with ZipFile(path) as bundle:
        if bundle.testzip() is not None or "results/raw.csv" not in bundle.namelist():
            raise ValueError("Архив повреждён или отсутствует raw.csv. Повторите этап 6.")
    print(f"Архив для скачивания: {path} ({path.stat().st_size:,} байт)", flush=True)
    files.download(str(path))

download_results()
''')
nb = dict(nbformat=4, nbformat_minor=5, cells=cells,
          metadata={'kernelspec':dict(name='python3',language='python',display_name='Python 3')})
(root/'lab3.ipynb').write_text(json.dumps(nb,ensure_ascii=False,indent=1)+'\n')
