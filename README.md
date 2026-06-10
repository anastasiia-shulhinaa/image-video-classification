# Deepfake Detection: CNN vs Fourier Transform vs LSTM

Курсова робота з порівняльного аналізу методів виявлення deepfake-зображень та відео.

## Структура проекту

```
cursova/
├── config.py               — усі гіперпараметри та шляхи
├── train.py                — навчання моделей
├── evaluate.py             — тестування + таблиця метрик
├── compare_results.py      — графіки порівняння
├── download_datasets.py    — завантаження та перевірка датасетів
├── data/
│   ├── image_dataset.py    — FaceForensics Images (HuggingFace)
│   └── video_dataset.py    — FaceForensicsC23 (локальна директорія)
├── models/
│   ├── cnn_model.py        — EfficientNet-B0
│   ├── fourier_model.py    — FFT log-magnitude → EfficientNet-B0
│   └── lstm_model.py       — ResNet50 (per frame) → LSTM → classifier
├── checkpoints/            — збережені ваги моделей (*.pt)
├── results/                — метрики та графіки
└── pyproject.toml          — залежності (uv)
```

---

## Встановлення

### 1. Встановити uv

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

### 2. Клонувати репозиторій та встановити залежності

```bash
git clone <repo-url>
cd cursova
uv sync
```

`uv sync` автоматично створює `.venv` та встановлює всі пакети з `pyproject.toml`.

### 3. (Опційно) GPU / CUDA на Linux

Розкоментуй блок `[tool.uv.sources]` у `pyproject.toml`, вкажи потрібну CUDA-версію і повторно запусти `uv sync`.

---

## Підготовка датасетів

### Крок 1 — Перевірити мітки датасету зображень

Завантаж датасет зображень через `hf` CLI:

```bash
HF_TOKEN=<твій_токен> uv run hf download RohanRamesh/faceforensics-images \
  --repo-type dataset --local-dir datasets/faceforensics-images
```

Після завантаження перевір структуру папок і при потребі оновни `_REAL_FOLDER` в `data/image_dataset.py`.

### Крок 2 — Завантажити датасет відео

> Датасет важить кілька ГБ. Переконайся, що маєш достатньо місця на диску.

```bash
HF_TOKEN=<твій_токен> uv run hf download bitmind/FaceForensicsC23 \
  --repo-type dataset --local-dir datasets/FaceForensicsC23
```

Завантажує `bitmind/FaceForensicsC23` до `datasets/FaceForensicsC23/`. Очікувана структура після завантаження:

```
datasets/FaceForensicsC23/
├── Real/               — 1 000 реальних відео   (label = 0)
├── Deepfakes/          — 1 000 deepfake відео   (label = 1)
├── Face2Face/          — 1 000 deepfake відео   (label = 1)
├── FaceShifter/        — 1 000 deepfake відео   (label = 1)
├── FaceSwap/           — 1 000 deepfake відео   (label = 1)
├── NeuralTextures/     — 1 000 deepfake відео   (label = 1)
└── DeepFakeDetection/  — 1 000 deepfake відео   (label = 1)
```

Якщо назви папок відрізняються — оновни `FAKE_FOLDERS` / `REAL_FOLDER` у `data/video_dataset.py`.

---

## Навчання

### CNN (аналіз просторових артефактів)

```bash
uv run train --model cnn
# або з кастомними параметрами:
uv run python train.py --model cnn --epochs 20 --lr 1e-4 --batch_size 32
```

### Fourier Transform (аналіз частотних артефактів)

```bash
uv run train --model fourier
```

### LSTM (часова динаміка відеокадрів)

```bash
uv run train --model lstm --batch_size 8
```

> Для LSTM використовуй `--batch_size 8` або `16` — кожен зразок є тензором `(T=16, C, H, W)`.

Кращий чекпоінт зберігається після кожної епохи у `checkpoints/<model>_best.pt`.

---

## Оцінювання та порівняння

### Оцінити всі навчені моделі

```bash
uv run evaluate
```

Виводить таблицю метрик і зберігає результати у `results/`:

```
======================================================
Model       Accuracy    F1 Score     ROC-AUC
------------------------------------------------------
CNN           0.9120      0.9050      0.9480
FOURIER       0.8870      0.8790      0.9210
LSTM          0.9340      0.9270      0.9610
======================================================
```

### Згенерувати графіки

```bash
uv run compare
```

Генерує у `results/`:

| Файл | Зміст |
|------|-------|
| `metrics_comparison.png` | Bar chart: Accuracy / F1 / ROC-AUC по моделях |
| `confusion_matrices.png` | Матриці помилок |
| `roc_curves.png` | ROC-криві всіх трьох моделей |
| `training_curves.png` | Loss та F1 по епохах |

---

## Конфігурація

Усі гіперпараметри знаходяться в `config.py`:

| Параметр | За замовчуванням | Опис |
|---|---|---|
| `image_size` | 224 | Розмір зображення для CNN/Fourier |
| `video_image_size` | 112 | Розмір кадру для LSTM |
| `frames_per_video` | 16 | Кількість кадрів на відео |
| `batch_size` | 32 | Розмір батчу (8–16 для LSTM) |
| `num_epochs` | 20 | Кількість епох навчання |
| `learning_rate` | 1e-4 | Початковий LR (cosine annealing) |
| `lstm_hidden_size` | 256 | Розмір прихованого стану LSTM |
| `lstm_num_layers` | 2 | Кількість шарів LSTM |
| `hf_real_class_idx` | 1 | Індекс "real" класу в HF датасеті |

---

## Управління пакетами (uv)

```bash
uv sync                  # встановити/оновити всі залежності
uv add <package>         # додати нову залежність
uv add --dev <package>   # додати dev-залежність
uv lock                  # оновити uv.lock без встановлення
uv run python <script>   # запустити довільний скрипт у .venv
```
