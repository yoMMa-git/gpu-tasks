"""Generate the submission bundle from one successful Colab run."""
import csv
from math import prod
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"


def plot(rows, ratio):
    fig, ax = plt.subplots(figsize=(8, 4.5), layout="constrained")
    positions = range(1, 5)
    if ratio:
        bars = ax.bar(positions, [r["direct_over_cudnn"] for r in rows], color="#32658a")
        ax.axhline(1, color="#a13d26", linestyle="--", label="Равное время")
        ax.bar_label(bars, fmt="%.2f", padding=3)
        ax.set_ylabel("Время Direct / время cuDNN")
    else:
        for key, name, delta, color in [
            ("direct_ms", "Direct", -0.19, "#32658a"),
            ("cudnn_ms", "cuDNN", 0.19, "#cb602a"),
        ]:
            bars = ax.bar([i + delta for i in positions], [r[key] for r in rows],
                          width=0.38, color=color, label=name)
            ax.bar_label(bars, fmt="%.4g", padding=3, fontsize=9)
        ax.set_ylabel("Медиана времени, мс")
    ax.set_xticks(list(positions))
    ax.set_xlabel("Конфигурация")
    ax.margins(y=0.2)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1), ncol=2)
    fig.savefig(RESULTS / ("ratio.png" if ratio else "timings.png"), dpi=160)
    plt.close(fig)


def experiment(rows):
    device = (RESULTS / "device_info.txt").read_text().strip()
    tests = (RESULTS / "tests.txt").read_text().splitlines()
    summary = next(line for line in tests if "100% tests passed" in line)
    def number(x, digits):
        return f"{x:.{digits}f}".replace(".", ",")

    lines = ["```text", device, "```", "", f"CTest — {summary}. [Протокол](results/tests.txt)",
             "", "Обе медианы взяты из [одного запуска](results/timings.csv). "
             "Отдельный прогон reference.csv служит для проверки окружения.",
             "", "| № | Direct, мс | cuDNN, мс | Direct / cuDNN | Макс. ошибка |",
             "|---|---:|---:|---:|---:|"]
    for i, row in enumerate(rows, 1):
        lines.append(f"| {i} | {number(row['direct_ms'], 6)} | {number(row['cudnn_ms'], 6)} | "
                     f"{number(row['direct_over_cudnn'], 4)} | {row['max_abs_error']:.6g} |")
    if all(r["max_abs_error"] == 0 for r in rows):
        lines += ["", "Для всех четырёх входов разность результатов Direct и cuDNN равна нулю "
                  "по каждому элементу. Это наблюдение относится к проверенным данным и настройкам FP32."]
    lines += ["", "![Медианы](results/timings.png)", "",
              "![Отношение времени](results/ratio.png)", "", "### Как менялось время", "",
              "Каждый коэффициент равен значению в следующей конфигурации, делённому на предыдущее.",
              "", "| Переход | Изменение | Число MAC | Время Direct | Время cuDNN |",
              "|---|---|---:|---:|---:|"]
    def mac(row):
        return prod(int(row[key]) for key in "nkpqcrs")

    for i, change in enumerate(["Вход 32×32 → 64×64", "Каналы 16 → 32", "Фильтр 3×3 → 5×5"]):
        a, b = rows[i:i+2]
        lines.append(f"| {i+1} → {i+2} | {change} | {number(mac(b)/mac(a), 2)}× | "
                     f"{number(b['direct_ms']/a['direct_ms'], 2)}× | "
                     f"{number(b['cudnn_ms']/a['cudnn_ms'], 2)}× |")
    ratios = [r["direct_over_cudnn"] for r in rows]
    if min(ratios) > 1:
        lines += ["", "cuDNN выполнила свёртку быстрее во всех четырёх конфигурациях. "
                  f"Отношение времени Direct к cuDNN составило от {number(min(ratios), 2)} "
                  f"до {number(max(ratios), 2)}."]
    if all(a < b for a, b in zip(ratios, ratios[1:])):
        lines += ["", "На каждом переходе время Direct росло сильнее, чем время cuDNN. "
                  "Поэтому отношение времени двух реализаций последовательно увеличивалось."]
    growth = rows[2]["direct_ms"] / rows[1]["direct_ms"]
    lines += ["", f"При удвоении числа каналов время Direct изменилось в {number(growth, 2)} раза. "
              "Число потоков осталось прежним, а каждый поток выполнил 288 MAC вместо 144. "
              "В прямой реализации эти операции последовательно обновляют одну сумму."]
    return "\n".join(lines)


def main():
    with (RESULTS / "timings.csv").open() as file:
        rows = list(csv.DictReader(file))
    if [r["case"] for r in rows] != [f"config{i}" for i in range(1, 5)]:
        raise ValueError("Нужны все четыре конфигурации bench_conv")
    for row in rows:
        for key in ("direct_ms", "cudnn_ms", "direct_over_cudnn", "max_abs_error"):
            row[key] = float(row[key])
    report = (ROOT / "REPORT.md").read_text()
    source = ROOT / "student/direct_conv.cu"
    for tag, value in [("experiment", experiment(rows)), ("source", f"```cpp\n{source.read_text()}```")]:
        start, end = f"<!-- {tag} -->", f"<!-- /{tag} -->"
        report = report[:report.index(start)+len(start)] + "\n" + value + "\n" + report[report.index(end):]
    plot(rows, False)
    plot(rows, True)
    with ZipFile(ROOT / "lab4-results.zip", "w", ZIP_DEFLATED) as archive:
        archive.writestr("REPORT.md", report)
        for path in [source, ROOT / "DEFENCE.md"]:
            archive.write(path, path.relative_to(ROOT))
        for name in ("tests.txt", "device_info.txt", "timings.csv", "reference.csv",
                     "timings.png", "ratio.png"):
            archive.write(RESULTS / name, f"results/{name}")


if __name__ == "__main__":
    main()
