# Сегментация птиц: U-Net

Весь именно КОД и ФАЙЛ ОПИСАНИЕ README.md ниже написан ллмокй по описанию тех экспов, которые я хочу видеть (сейчас бы в 26 году целиком код руками писать кнч...), в ответах на вопросы она не участвовала (а жаль)

*доуточню на всякий случай еще раз: описания я писал сам, код под них подгонял клод код, да. если ведь код нужно было писать руками... то я пожалуй не буду это комментировать)))

U-Net с энкодером ConvNeXt-Small (timm, веса ImageNet-1k) и собственным декодером. Модель предсказывает
бинарную маску птицы: 255 — птица, 0 — фон.

| эксперимент | энкодер, вход | изменения | val IoU |
|---|---|---|---|
| exp1 | ResNet-34, 256 | baseline: только отражение | 0.9073 |
| exp2 | ResNet-34, 384 | + полный набор аугментаций | 0.9165 |
| exp3 | ConvNeXt-S, 384 | + сильный энкодер | 0.9234 |
| **exp4** | **ConvNeXt-S, 448** | **+ input skip, scSE, Lovasz, EMA** | **0.9252** |

Метрика — средний IoU на val (1406 изображений) в исходном разрешении; птица в GT — значение ≥ 128.

- **Веса лучшей модели (exp4):** [best.pt](https://github.com/meowser52/ml_Avito_practice_course_task_4/releases/download/v1.0/best.pt) из релиза `v1.0`, 215 MB. Скрипт ниже кладет их в `weights/best.pt`.
- **Конфигурация обучения:** [`configs/exp4_convnext_small_448_ema.yaml`](configs/exp4_convnext_small_448_ema.yaml);
  фактическая, как она записана при обучении, — [`results/runs/exp4_convnext_small_448_ema/config.yaml`](results/runs/exp4_convnext_small_448_ema/config.yaml)
  (с `data.cache_in_memory=true` из командной строки).
- Отчёт: [`report.md`](report.md), ответы на вопросы: [`answers.md`](answers.md).

## Установка

Python ≥ 3.10 (проверено на 3.11 и 3.12).

```bash
git clone https://github.com/meowser52/ml_Avito_practice_course_task_4.git && cd ml_Avito_practice_course_task_4
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python scripts/download_weights.py   # -> weights/best.pt, проверка sha256
```

Данные распакуйте так, чтобы получилось `data/train/{images,gt}` и `data/val/{images,gt}`.
Точные версии окружения обучения — в `requirements-lock.txt`.

## Обучение

```bash
python train.py --config configs/exp4_convnext_small_448_ema.yaml --data-root data --runs-dir runs data.cache_in_memory=true
```

`data.cache_in_memory=true` держит JPEG/PNG в памяти (~1 GB RAM) и ускоряет эпоху на медленном диске, на
результат не влияет. В `runs/<name>/` сохраняются `best.pt`, `last.pt`, `metrics.csv`, `train.log`,
`config.yaml` и логи TensorBoard: `tensorboard --logdir runs` (логи запусков из отчёта —
`tensorboard --logdir results/runs`). Повторный запуск с теми же аргументами продолжает прерванное обучение
с `last.pt`. Параметры можно переопределить из командной строки, например `train.epochs=10`.
Остальные эксперименты: `configs/exp1_*.yaml` … `configs/exp3_*.yaml`.

## Оценка на val

```bash
python evaluate.py --checkpoint weights/best.pt --data-root data --split val
```

Ожидаемый результат: `iou/majority_vs_gt_majority` = 0.9252. Для модели, обученной командой выше:
`--checkpoint runs/exp4_convnext_small_448_ema/best.pt`. Без GPU быстрее `--device cpu --backend onnx`
(≈0.2 с на изображение вместо 1.6 с, маски те же).

## Маски для новой папки

```bash
python predict.py --checkpoint weights/best.pt --input-dir path/to/test/images --output-dir predictions/test
python evaluate.py --pred-dir predictions/test --gt-dir path/to/test/gt   # IoU, если есть разметка
```

`images/<птица>/<имя>.jpg` → `predictions/test/<птица>/<имя>.png`: одноканальный PNG 0/255 размера
исходного изображения. Можно передать и папку сплита: если в ней есть `images/`, берётся она.
Ускоренный вариант: NVIDIA GPU — `--device cuda --backend fp16_cudagraphs`, Apple MPS — `--device mps --backend fp16`,
CPU — `--device cpu --backend onnx`.

## Ускоренный инференс

```bash
python benchmark.py --checkpoint weights/best.pt --data-root data --warmup 30 --backends fp32 fp16 fp16_compile fp16_cudagraphs --out results/benchmark/gpu.json
python benchmark.py --checkpoint weights/best.pt --data-root data --warmup 30 --device mps --out results/benchmark/mps.json    # Apple Silicon: fp32 vs fp16
python benchmark.py --checkpoint weights/best.pt --data-root data --warmup 5 --device cpu --num-images 200 --out results/benchmark/cpu.json  # fp32 vs ONNX Runtime
```

Batch 1; время на изображение без декодирования JPEG и ресайза (они одинаковы для всех вариантов):

| устройство | изображений | PyTorch fp32 | ускоренный вариант | ускорение | IoU fp32 → ускоренный |
|---|---|---|---|---|---|
| NVIDIA A100 | 1406 | 18.22 мс | `fp16_cudagraphs`: 6.24 мс | 2.92× | 0.9252 → 0.9252 |
| NVIDIA RTX 2080 Ti | 1406 | 19.56 мс | `fp16_cudagraphs`: 8.69 мс | 2.25× | 0.9252 → 0.9252 |
| Apple M5 Pro, MPS | 1406 | 44.70 мс | `fp16`: 26.79 мс | 1.67× | 0.9252 → 0.9252 |
| Apple M5 Pro, CPU | 200 | 1569 мс | `onnx` (ONNX Runtime): 190 мс | 8.25× | 0.9317 → 0.9317 |

Подробности и методика — в [`report.md`](report.md#5-ускорение-инференса).

## Google Colab

Архив данных — `MyDrive/birds-hw/data.zip`, среда выполнения с GPU. Чекпоинты и логи пишутся на Drive,
поэтому после разрыва сессии та же ячейка продолжит обучение с `last.pt`.

```python
import subprocess, sys
from pathlib import Path
from zipfile import ZipFile
from google.colab import drive

drive.mount("/content/drive")
drive_root = Path("/content/drive/MyDrive/birds-hw")
runs_dir = drive_root / "runs"
runs_dir.mkdir(parents=True, exist_ok=True)

repo_dir = Path("/content/ml_Avito_practice_course_task_4")
if not repo_dir.exists():
    subprocess.run(["git", "clone", "https://github.com/meowser52/ml_Avito_practice_course_task_4.git", str(repo_dir)], check=True)
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-r", str(repo_dir / "requirements.txt")], check=True)

extract_dir = Path("/content/birds-data")
if not (extract_dir / "data").exists():
    with ZipFile(drive_root / "data.zip") as archive:
        archive.extractall(extract_dir)
data_root = extract_dir / "data"

subprocess.run([sys.executable, "train.py", "--config", "configs/exp4_convnext_small_448_ema.yaml",
                "--data-root", str(data_root), "--runs-dir", str(runs_dir), "data.num_workers=2"],
               cwd=repo_dir, check=True)
```

На T4 обучение идёт во float16 (bf16 там не поддерживается аппаратно).

## Структура

| файл | что внутри |
|---|---|
| `birdseg/data.py` | поиск пар, чтение изображений и масок, `Dataset` |
| `birdseg/transforms.py` | аугментации и предобработка |
| `birdseg/model.py` | U-Net: энкодер timm, декодер, skip connections |
| `birdseg/losses.py`, `birdseg/metrics.py` | BCE + Dice (+ Lovasz), IoU по правилу задания |
| `birdseg/engine.py`, `birdseg/trainer.py` | эпоха обучения, валидация, чекпоинты, TensorBoard |
| `birdseg/inference.py`, `birdseg/postprocess.py`, `birdseg/evaluation.py` | инференс, постпроцессинг, подсчёт IoU |
| `train.py`, `evaluate.py`, `predict.py`, `benchmark.py` | точки входа |
| `configs/` | YAML-конфиги (`base.yaml` + отличия каждого эксперимента) |
| `results/` | метрики, конфиги и логи TensorBoard запусков (у повтора exp1 — без TensorBoard), графики, бенчмарки |
| `scripts/` | графики, примеры предсказаний, абляция постпроцессинга, загрузка весов |
| `tests/` | `python -m pytest -q` |

## Разметка

Маски в данных не бинарные: значения 0/51/102/153/204/255 (мягкая разметка CUB). Здесь птица — значение
≥ 128, то есть `> 127`. Модель дополнительно выдаёт каналы для правил «> 0» и «= 255»: `--target any` /
`--target all` в `predict.py` и `evaluate.py`.
