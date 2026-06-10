# Запуск на Lightning AI (GPU) — отримання справжніх метрик

Мета: прогнати `evaluate.py` на **GPU** і згенерувати таблицю/графіки метрик
через `compare_results.py`. Перетреновувати моделі НЕ треба — лише inference
на готових checkpoints.

---

## 0. Що знадобиться перенести на Studio

| Що | Звідки | Обовʼязково? |
|----|--------|--------------|
| Код проєкту | git clone або drag-drop | так |
| **Checkpoints** `checkpoints/*.pt` | завантажити вручну (вони в `.gitignore`!) | так |
| **Image-датасет** `dataset/ff-images/data/*.parquet` | завантажується скриптом (крок 3) | так (для фото-метрик) |
| Video-датасет `datasets/FaceForensicsC23` | скрипт `--videos` | лише для `cnn_lstm`/`lstm` |

> ⚠️ `checkpoints/*.pt` і `dataset/` ігноруються git-ом — після `git clone` їх не буде.
> Перетягни папку `checkpoints/` у файловий менеджер Studio вручну
> (або через `Lightning Drive` / `scp`).

---

## 1. Створити Studio з GPU

1. Зайди на **lightning.ai** → **Studios** → **New Studio**.
2. Запусти Studio, натисни перемикач **CPU → GPU** і обери, напр., **T4** або **L4**
   (для inference вистачить найдешевшого GPU).
3. Відкрий вбудований **Terminal**.

---

## 2. Отримати код і встановити uv

```bash
# якщо проєкт у git:
git clone <твій-репозиторій> cursova && cd cursova
# або просто завантаж/розпакуй проєкт і перейди в його папку

# встановити uv (якщо немає)
curl -LsSf https://astral.sh/uv/install.sh | sh
source $HOME/.local/bin/env

# створити .venv і встановити залежності (поки CPU-збірка torch)
uv sync
```

## 3. Поставити CUDA-збірку PyTorch (ключовий крок для GPU)

`uv sync` ставить CPU-torch. Замінюємо на CUDA-збірку:

```bash
uv pip install --reinstall torch torchvision \
  --index-url https://download.pytorch.org/whl/cu121

# перевірка, що GPU видно:
uv run python -c "import torch; print('CUDA:', torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```
Очікуваний вивід: `CUDA: True  Tesla T4` (або інша назва GPU).
Код сам обере `cuda` через `config.device` — нічого міняти не треба.

## 4. Завантажити image-датасет (parquet із HuggingFace)

```bash
uv run python -c "from huggingface_hub import snapshot_download; \
snapshot_download('RohanRamesh/faceforensics-images', repo_type='dataset', local_dir='dataset/ff-images')"
```
Це покладе parquet-файли у `dataset/ff-images/data/` — саме там, де їх чекає
`config.image_parquet_dir`.

## 5. (Опційно) Завантажити video-датасет — лише для cnn_lstm / lstm

```bash
uv run python download_datasets.py --videos --subset   # Real + Deepfakes, ~400 МБ
```
Якщо відео-моделі не потрібні — пропусти цей крок, у `evaluate.py` вони
автоматично скіпнуться (немає даних/чекпойнта).

---

## 6. Запустити оцінку та побудувати графіки

```bash
uv run python evaluate.py          # inference на тесті -> results/*.json
uv run python compare_results.py   # таблиця + PNG-графіки
```

`evaluate.py` пройде по `cnn, cnn_small, fourier, fourier_cnn, vit, cnn_lstm, lstm`
і **пропустить** ті, де немає checkpoint/даних.

### Скільки триватиме
На GPU inference у ~20–50× швидший за CPU: повний тест (~24k зображень) — це
**~1–3 хв на модель**, усі 5 фото-моделей — **~10–15 хв** разом.

---

## 7. Що зʼявиться в `results/`

- `comparison.json` — зведені метрики (Accuracy / F1 / ROC-AUC)
- `metrics_comparison.png` — bar-chart порівняння
- `confusion_matrices.png` — матриці плутанини
- `roc_curves.png` — ROC-криві (із `*_raw.json`)
- `training_curves.png` — криві навчання (якщо є `*_history.json`)

Завантаж `results/` назад собі (drag-drop або `Lightning Drive`) — це й буде
розділ «Результати» курсової.

---

## Якщо `cu121` лається на версію torch

Прибери жорстку версію й дай uv підібрати сумісну:
```bash
uv pip install --reinstall "torch" "torchvision" --index-url https://download.pytorch.org/whl/cu124
```
(спробуй `cu124`, якщо `cu121` не підійде до драйвера Studio).
