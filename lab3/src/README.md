# ЛР3. Оптимизация матричного умножения на GPU

Учебный проект для NVIDIA/CUDA. Одна работа для всех: **Naive → Tiled/shared memory → Register blocking**. Tensor Core/WMMA — необязательное задание (*) только на подходящем GPU.

Полная методичка выдаётся отдельно. Команды ниже относятся именно к этому архиву.

## 1. Что находится в архиве

```text
lab3/
  README.md
  CHANGES.md
  NVIDIA/
    CMakeLists.txt
    gtest/
      CMakeLists.txt
      matmul.h              # студент пишет GPU kernels и три функции здесь
      matmul.cu             # отдельные локальные тесты каждого этапа
    include/
      gemm_common.hpp       # CPU BLAS, входные данные, численные проверки
      cuda_support.hpp      # GPU BLAS, память, обработка ошибок
      dispatch.hpp          # подключение учебных функций
    bench/
      bench_matmul.cu       # готовые измерения, проверка и CSV
    tools/
      device_info.cu        # характеристики GPU и compute capability
      emit_code.cu          # получение PTX / отчёта ptxas
      cpu_selfcheck.cpp     # проверка CPU-эталона независимо от GPU
    task/
      TASK.md               # требования к трём этапам и заданию (*)
  scripts/
    run_experiments.sh      # серия измерений на 256/512/1024/2048
    summarize.py            # медиана, разброс, GFLOP/s, ускорения
    plot_results.py         # графики по измеренным данным
```

Каталоги сборки и результатов создаются командами. Готовых студенческих решений, чужих бинарников и результатов измерений в архиве нет. GoogleTest работает локально; Google-аккаунт для его запуска не нужен. [1]

Основной файл для изменений: `NVIDIA/gtest/matmul.h`. Вспомогательные kernels можно вынести в свои заголовки рядом с ним. Эталоны, тесты и установленные библиотеки CUDA/cuBLAS/Thrust/GoogleTest изменять не требуется. Сохраните выданный архив и работайте в распакованной копии.

## 2. Среда

Нужны NVIDIA GPU, совместимые драйвер и CUDA Toolkit с `nvcc`, cuBLAS и заголовками Thrust, CMake ≥ 3.20, C++17, CBLAS (рекомендуется OpenBLAS), GoogleTest, Python 3. Команды приведены для Linux или Ubuntu в WSL2. Нужен CUDA Toolkit 11.0 или новее, поддерживающий именно ваш GPU и host-компилятор; не устанавливайте произвольную старую версию для новой видеокарты.

Ubuntu/Debian — общие зависимости (это не установка CUDA/драйвера):

```bash
sudo apt update
sudo apt install build-essential cmake libgtest-dev libopenblas-dev unzip python3
# Только для графиков:
sudo apt install python3-matplotlib
```

Проверка CUDA:

```bash
nvidia-smi
nvcc --version
cmake --version
g++ --version
```

В Windows используется WSL2 с NVIDIA-драйвером в Windows и CUDA Toolkit внутри WSL. Linux display driver NVIDIA внутри WSL не устанавливают. WSL без физического NVIDIA GPU его не заменяет. В Colab архив распаковывается в GPU-runtime; shell-команды удобно выполнять в ячейках `%%bash`, повторяя `cd` в каждой новой ячейке. Версия CUDA в `nvidia-smi` характеризует поддержку драйвером, версия установленного компилятора определяется через `nvcc --version`. [5]

## 3. Распаковка и архитектура GPU

Распакуйте выданный преподавателем архив `lab3_students.zip`. После распаковки:

```bash
cd lab3/NVIDIA
mkdir -p build/tools
nvcc -std=c++17 tools/device_info.cu -o build/tools/device_info
./build/tools/device_info
ARCH=$(./build/tools/device_info --arch)
printf 'Архитектура для CMake: %s\n' "$ARCH"
```

`device_info` выбирает текущий CUDA device, по умолчанию первое видимое устройство. При нескольких GPU задайте `CUDA_VISIBLE_DEVICES` до всех команд, включая сборку и измерения.

Например, compute capability `8.6` соответствует значению `86`, но копировать это число без проверки своей карты нельзя. Архитектура передаётся параметром CMake; жёсткого `90` в исходниках больше нет. Это выполняет студент, без редактирования установленных библиотек. [2]

Если `nvcc` не поддерживает полученное значение, необходимо использовать совместимый с GPU toolkit. При смене GPU/компилятора создавайте новый каталог сборки и заново определяйте `ARCH`.

## 4. Сборка

Все следующие команды до раздела 9 выполняются из `lab3/NVIDIA`.

```bash
cmake -S . -B build \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_ARCHITECTURES="$ARCH" \
  -DBLA_VENDOR=OpenBLAS
cmake --build build -j2
```

При новой shell-сессии сначала восстановите переменную `ARCH` предыдущей командой. Вместо `-DBLA_VENDOR=OpenBLAS` можно использовать другую CBLAS-совместимую библиотеку; CMake проверяет наличие `cblas_sgemm`, а не только Fortran BLAS.

CMake не скачивает GoogleTest или другие зависимости из интернета. Они должны быть установлены в системе. При необходимости нестандартного пути используются `CUDAToolkit_ROOT`, `CBLAS_INCLUDE_DIR` и `CMAKE_PREFIX_PATH`.

## 5. Сначала проверить только эталоны

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
./build/cpu_selfcheck
./build/gtest/test_matmul --gtest_filter='*Reference*'
```

Либо:

```bash
ctest --test-dir build -R '^(CPU_SELF_CHECK|Reference)$' --output-on-failure
```

CPU-эталон проверяется отдельной прямой реализацией с накоплением в `double` на малых матрицах. Тест `Reference` сравнивает cuBLAS с CPU BLAS. GPU должен быть доступен при запуске CUDA-теста; без GPU это ошибка окружения, а не успешно пройденный тест.

До написания kernels проверки `Naive`, `Tiled` и `Registers` завершаются сообщением `TODO: implement …`. Это ожидаемо: заготовки не подменяются cuBLAS и не пропускаются как выполненные.

## 6. Контракт данных — прочитать перед реализацией

Как в GPU-ветке исходного архива, используется **column-major**, без транспонирования:

```text
A: M × K     A(row, p)   = A[row + p*M]
B: K × N     B(p, col)   = B[p + col*K]
C: M × N     C(row, col) = C[row + col*M]

C = alpha*A*B + beta*C0
lda=M, ldb=K, ldc=M
```

В методичке есть иллюстративный naive kernel с row-major индексами. Его индексы нельзя копировать без адаптации: в этом проекте используйте формулы выше. Формат CPU BLAS и cuBLAS здесь согласован, в том числе для прямоугольных матриц. [3]

Три обязательные реализации используют `float`, работают для положительных M,N,K, включая размеры, не кратные tile, и учитывают `alpha`, `beta`. При `beta=0` старое значение C читать не нужно: отдельный тест задаёт C0 с NaN. A и B изменять нельзя; размер контейнеров сохраняется. Входные и выходные массивы не перекрываются.

Сигнатуры из архива сохранены, в конце добавлен параметр с настройками:

```cpp
const lab3::LaunchConfig& launch = {}
// launch.tile: 8, 16 или 32
// launch.reg_m, launch.reg_n: 1, 2 или 4
```

Для naive/tiled один блок обрабатывает tile × tile выходных элементов. Для register blocking один поток вычисляет `reg_m × reg_n` элементов. Удобная схема для column-major: `threadIdx.x` соответствует строке, `threadIdx.y` — столбцу; для register blocking размеры блока равны `tile/reg_m` на `tile/reg_n`. Можно выбрать другое корректное распределение, но параметры эксперимента должны реально влиять на запуск.

Значения tile/register tile удобно передавать compile-time специализациям через `switch` в host-функции. Размер shared memory и число накопителей должны соответствовать выбранной конфигурации; не следует просто игнорировать `launch`.

Все kernels запускаются в default stream. Не создавайте другой stream без соответствующей адаптации таймера и проверок. Буферы A/B/C создаёт готовый стенд; в обязательных функциях нужны собственные kernels, а не повторные копирования CPU↔GPU или новые cuBLAS handles. В конце проверяйте `cudaGetLastError()` и возвращайте `CUBLAS_STATUS_SUCCESS`. Синхронизацию выполняет вызывающая программа.

## 7. Реализация и локальные проверки по этапам

В `gtest/matmul.h` последовательно заполните:

| Этап | Функция | Что сделать |
|---|---|---|
| 1 | `RunGPUImplNaive` | Один поток вычисляет элемент C, A/B читаются из global memory |
| 2 | `RunGPUImplLDS` | Совместная загрузка tiles в shared memory, синхронизация и повторное использование |
| 3 | `RunGPUImplRegisters` | Несколько накопителей на поток; reuse данных внутри потока |
| (*) | `RunGPUImplTensorCore` | Только необязательное задание с WMMA |

После реализации соответствующего этапа:

```bash
cmake --build build -j2
./build/gtest/test_matmul --gtest_filter='*Naive*'
# После этапа 2:
./build/gtest/test_matmul --gtest_filter='*Tiled*'
# После этапа 3:
./build/gtest/test_matmul --gtest_filter='*Registers*'
```

Тесты включают маленькие и прямоугольные матрицы, неполные tiles, разные alpha/beta, восстановление C0 перед повтором, проверку неизменности A/B и tile=8/16/32. Ошибка результата оценивается поэлементно:

```text
abs(result - reference) <= 1e-4 + 1e-3 * abs(reference)
```

NaN/Inf в результате — ошибка. Большие квадратные размеры 1024 и 2048 также проверяются программой измерений перед записью каждого результата. После трёх обязательных реализаций:

```bash
ctest --test-dir build --output-on-failure
```

Либо из `build/` как в методичке: `./gtest/test_matmul`, `ctest --output-on-failure`, `cmake --build . --target check`. В этой версии невыполненная обязательная функция означает провал соответствующего теста.

## 8. Измерение производительности

Сначала можно измерить только готовые эталоны:

```bash
./build/bench/bench_matmul --impl references \
  --m 256 --n 256 --k 256 --csv results/references.csv
```

После Naive:

```bash
./build/bench/bench_matmul --impl cpu,cublas,naive \
  --m 512 --n 512 --k 512 --tile 16 --csv results/naive.csv
```

После всех обязательных этапов:

```bash
./build/bench/bench_matmul --impl core \
  --m 1024 --n 1024 --k 1024 --tile 16 \
  --warmup 3 --repeats 10 --csv results/core.csv
```

Исследование tile и register tile:

```bash
for t in 8 16 32; do
  ./build/bench/bench_matmul --impl naive,tiled,registers \
    --m 512 --n 512 --k 512 --tile "$t" --csv results/tiles.csv
done
./build/bench/bench_matmul --impl registers \
  --m 512 --n 512 --k 512 --tile 16 --reg-m 4 --reg-n 4 \
  --csv results/tiles.csv
```

Справка: `./build/bench/bench_matmul --help`.

### Что измеряет стенд

`cpu_call`: время вызова CPU BLAS через `std::chrono::steady_clock`.

`gpu_operation_events`: интервал CUDA Events вокруг полного вызова выбранной GPU-функции. При одном kernel это его интервал выполнения с расходами постановки в stream; если функция запускает несколько kernels, измеряются все этапы. Внутренние преобразования форматов/выделения памяти, добавленные студентом в функцию, также влияют на этот интервал. Это не обещание «чистого аппаратного времени единственного kernel» для произвольной реализации. [4]

`host_wait_ms`: время CPU от начала постановки операции до завершения ожидания; для CPU совпадает с `time_ms`. Это не end-to-end время с передачей матриц.

Вне измеряемого участка остаются создание входов, основные device-буферы, создание cuBLAS handle, загрузка A/B, восстановление C0, копирование результата на CPU и его проверка. C0 восстанавливается перед КАЖДЫМ прогревом и измерением, поэтому `beta != 0` не приводит к накоплению результата между повторами.

Стандартно выполняются 3 прогрева и 10 отдельных замеров. Каждый измеренный результат проверяется до записи CSV. CPU и GPU используют одинаковые входы. Все GPU kernels и events должны использовать default stream. cuBLAS baseline явно настроен на `CUBLAS_PEDANTIC_MATH` для FP32; это указано в CSV. [3]

Формула: `GFLOP/s = 2*M*N*K / (time_ms*1e6)`. Это стандартная оценка по GEMM; операции масштабирования и преобразования форматов отдельно в числитель не добавляются.

В CSV записываются M/N/K, alpha/beta, tile, register tile, seed, номер повтора, границы таймера, время, GFLOP/s, погрешность, модель GPU, compute capability, runtime/driver API и настройки потоков CPU. Ошибки или незаполненные заготовки останавливают программу с ненулевым кодом; фиктивные результаты не создаются.

CSV дописывается. Для новой независимой серии используйте новый файл или новый каталог. Не смешивайте GPU, precision, beta, драйверы и CPU thread count в одном сравнении.

## 9. Серия экспериментов и обработка результатов

Вернитесь из `lab3/NVIDIA` в `lab3`:

```bash
cd ..
./scripts/run_experiments.sh references
# После трёх обязательных этапов:
./scripts/run_experiments.sh core
```

Скрипт создаёт новый `results/<дата>_core/` с `system.txt`, `raw.csv`, `summary.csv`. Он проверяет 256/512/1024/2048, tile=8/16/32 и дополнительные register tiles. Для частичной готовности доступны режимы `naive`, `tiled`, `registers`; эталоны добавляются во всех сериях. Существующий каталог не перезаписывается.

Для отдельного CSV:

```bash
python3 scripts/summarize.py NVIDIA/results/core.csv --output results/summary.csv
python3 scripts/plot_results.py results/summary.csv --out results/plots
```

`summary.csv` содержит медиану, минимум, максимум, стандартное отклонение, GFLOP/s, максимальную погрешность и ускорения. `speedup_vs_cpu` использует CPU-вызов без передач; `speedup_vs_best_naive` — лучшую медиану naive среди измеренных конфигураций той же задачи и среды. `speedup_vs_best_tiled` аналогично сравнивает с лучшей tiled-версией, а `efficiency_vs_cublas_pct` показывает отношение GFLOP/s к cuBLAS в процентах. Это не ускорение полного приложения. Без соответствующего baseline поле остаётся пустым.

Графики строятся только по реальным данным из CSV; для штатной серии квадратных матриц создаются отдельные PNG для времени и GFLOP/s. Наличие NVIDIA GPU для обработки уже собранного CSV не требуется.

## 10. Register usage и PTX

Из `lab3/NVIDIA`:

```bash
ARCH=$(./build/tools/device_info --arch)
cmake -S . -B build -DCMAKE_CUDA_ARCHITECTURES="$ARCH" -DLAB3_PTXAS_VERBOSE=ON
cmake --build build --clean-first -j2 2>&1 | tee build/registers.log
mkdir -p results/code
nvcc -std=c++17 -arch="sm_${ARCH}" -Iinclude -Igtest \
  --ptx tools/emit_code.cu -o results/code/student.ptx
```

После заполнения функций найдите имена собственных kernels, число регистров, shared memory, spills, обращения к памяти и FMA в сгенерированном коде. Заготовки с TODO не содержат вычислительного kernel: анализ до реализации не имеет смысла.

При установленных профилировщиках можно запускать, например:

```bash
nsys profile -o results/gemm_profile ./build/bench/bench_matmul \
  --impl registers --m 1024 --n 1024 --k 1024 --repeats 3 --csv results/profile.csv
ncu --set basic ./build/bench/bench_matmul \
  --impl registers --m 512 --n 512 --k 512 --repeats 1 --csv results/profile_ncu.csv
```

Время под профилировщиком не смешивается с обычными измерениями. Если PMU GPU недоступен в среде, остаются замеры CUDA Events и отчёт ptxas.

## 11. Tensor Core / WMMA (*)

Не относится к обязательной части. Наличие compute capability ≥ 7.0 само по себе не является универсальной проверкой наличия Tensor Cores на каждой модели GPU. Проверьте модель и поддерживаемые FP16 WMMA инструкции. Исходники обязательных этапов не используют WMMA и компилируются при выключенной опции. [5]

После реализации `RunGPUImplTensorCore`:

```bash
cmake -S . -B build -DCMAKE_CUDA_ARCHITECTURES="$ARCH" -DLAB3_ENABLE_WMMA=ON
cmake --build build -j2
./build/gtest/test_matmul --gtest_filter='Optional.*'
./build/bench/bench_matmul --impl cpu,cublas,wmma \
  --m 512 --n 512 --k 512 --half-exact --csv results/wmma.csv
```

Учебный дополнительный контракт: FP16 A/B, FP32 accumulation/output, M/N/K кратны 16. Интерфейс по-прежнему принимает float-векторы; нужные преобразования делает собственная функция. Начальные тестовые входы кратны 1/32 и точно представимы в FP16, чтобы отделить ошибки алгоритма от ошибки преобразования. Допуск проверок `2e-3 + 2e-3*abs(ref)`. Сравнивайте с теми же входами CPU/cuBLAS, явно отмечая смешанную точность. При исследовании произвольных входов отдельно оцените ошибку преобразования в FP16.

Для PTX используйте предыдущую команду с `-DLAB3_ENABLE_WMMA=1`. Проверяйте инструкции `wmma`/`mma`; одного более быстрого времени недостаточно для подтверждения Tensor Core реализации.

Если подходящего GPU нет, оставьте `LAB3_ENABLE_WMMA=OFF` (по умолчанию). Никакой замены дополнительного задания не требуется. Для возвращения к обычной сборке задайте `-DLAB3_ENABLE_WMMA=OFF` явно.

## 12. Быстрые решения проблем

- `TODO: implement …`: заполните указанную функцию. Для проверки окружения запускайте фильтр `*Reference*`.
- `Unknown CUDA architecture` / `no kernel image`: проверьте `ARCH`, поддержку GPU в toolkit; пересоберите в новом каталоге.
- Не найден `cblas.h` / `cblas_sgemm`: установите CBLAS-разработческие пакеты; не подменяйте эталон нулями.
- Не найден GoogleTest: установите `libgtest-dev`; это локальная библиотека. Для одной программы измерений можно собрать с `-DBUILD_TESTING=OFF`, но обязательные проверки перед сдачей всё равно нужны.
- Результат транспонирован: проверьте column-major индексы из раздела 6.
- Ошибка только при `beta != 0`: используйте C0 в эпилоге; не прибавляйте его внутри каждой итерации по K.
- Ошибка на некратных размерах: за пределами A/B загрузите нули; барьеры должны достигаться согласованно всем блоком.
- `illegal memory access`: `compute-sanitizer --tool memcheck ./build/gtest/test_matmul --gtest_filter='*Naive*'` (после реализации).
- При измерениях мешает сторонняя нагрузка: остановите её, используйте один GPU и новую серию результатов; не оценивайте студента по абсолютной скорости карты.

Для независимой проверки CPU-кода без CUDA существует технический режим:

```bash
cmake -S NVIDIA -B NVIDIA/build-cpu -DLAB3_CPU_ONLY=ON
cmake --build NVIDIA/build-cpu -j2
ctest --test-dir NVIDIA/build-cpu --output-on-failure
```

Это проверка эталона, а не способ выполнить GPU-задания без GPU.

## 13. Связь с выданной методичкой

Названия `RunGPUImplNaive`, `RunGPUImplLDS`, `RunGPUImplRegisters`, `RunGPUImplTensorCore`, `gtest/matmul.h` и `gtest/test_matmul` сохранены. Этапы naive → tiled → registers и необязательное WMMA соответствуют текущей постановке.

В этой подготовленной редакции отличаются только инфраструктурные действия: вместо правки фиксированного `90` передаётся `CMAKE_CUDA_ARCHITECTURES`; вместо cuBLAS внутри учебных функций стоят TODO; корректность проверяется для каждого этапа отдельно; измерения уже реализованы в `bench_matmul`. Не нужно добавлять собственные таймеры, чтобы получить требуемые метрики. Учтите column-major контракт вместо row-major иллюстрации методички.

Выданный здесь пакет содержит NVIDIA-ветку. AMD/rocBLAS из общего архива и соответствующие альтернативные команды методички к этому пакету не относятся.

## Справочные материалы

[1] GoogleTest, локальные тесты и фильтры: https://google.github.io/googletest/advanced.html

[2] CMake, CUDA architectures: https://cmake.org/cmake/help/latest/variable/CMAKE_CUDA_ARCHITECTURES.html

[3] NVIDIA cuBLAS, layout и math mode: https://docs.nvidia.com/cuda/cublas/index.html

[4] NVIDIA CUDA Best Practices, измерения: https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/index.html

[5] NVIDIA CUDA Programming Guide: https://docs.nvidia.com/cuda/cuda-programming-guide/index.html


