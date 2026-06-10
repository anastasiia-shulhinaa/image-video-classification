# Запуск на Kaggle (безкоштовний GPU) — справжні метрики

Kaggle Notebooks дають безкоштовний GPU (T4×2 / P100) і torch уже з CUDA.
Перетреновувати моделі НЕ треба — лише inference на готових checkpoints.

---

## Крок 1. Підготувати дані для завантаження (на своєму компʼютері)

Kaggle не бачить твій локальний проєкт, тому треба завантажити його як **Kaggle Dataset**.
Збери в один ZIP лише потрібне:

```
cursova/
├── config.py
├── evaluate.py
├── compare_results.py
├── models/            (усі .py)
├── data/              (усі .py)
└── checkpoints/       ← ТІЛЬКИ канонічні файли:
        cnn_best.pt  cnn_small_best.pt  fourier_best.pt
        fourier_cnn_best.pt  vit_best.pt  cnn_lstm_best.pt
```

**НЕ клади** у ZIP: `.venv/`, `dataset/`, `datasets/`, `gallery/`, `__pycache__/`,
а також дублікати `image-video-classification_checkpoints_*.pt` (зайва вага).

> Image-датасет качати в ZIP не треба — він завантажиться прямо на Kaggle з HuggingFace (крок 4).

---

## Крок 2. Створити Kaggle Dataset

1. kaggle.com → **Datasets** → **New Dataset**.
2. Перетягни ZIP (або папку), назви, напр., `cursova-project` → **Create**.
3. Запамʼятай slug — він стане шляхом `/kaggle/input/cursova-project/`.

---

## Крок 3. Створити Notebook з GPU

1. На сторінці датасету → **New Notebook** (датасет одразу підключиться).
2. Праворуч **Settings / Session options**:
   - **Accelerator → GPU T4 x2** (або P100)
   - **Internet → On**  ← обовʼязково, інакше не завантажиться датасет/пакети
3. Далі вставляй клітинки нижче по черзі.

---

## Клітинка 1 — перевірити GPU
```python
!nvidia-smi -L
import torch
print("torch", torch.__version__, "| CUDA:", torch.cuda.is_available(), "|", torch.cuda.get_device_name(0))
```

## Клітинка 2 — скопіювати проєкт у робочу папку
Kaggle часто загортає вміст ZIP у підпапку (напр. `.../cursova-project/cursova/`),
тому шлях не вписуємо вручну, а **автоматично шукаємо папку з `config.py`**:
```python
import os, shutil, glob

hits = glob.glob("/kaggle/input/**/config.py", recursive=True)
assert hits, "config.py не знайдено під /kaggle/input — перевір, що датасет завантажився"
SRC = os.path.dirname(hits[0])
DST = "/kaggle/working/cursova"

shutil.copytree(SRC, DST, dirs_exist_ok=True)
os.chdir(DST)
print("SRC:", SRC)
print("CWD:", os.getcwd())
print("checkpoints:", os.listdir("checkpoints"))
```

## Клітинка 3 — доставити відсутні пакети
```python
!pip install -q timm datasets huggingface_hub
```
(torch / torchvision / sklearn / matplotlib / seaborn / tqdm на Kaggle вже є.)

## Крок 4 — тестовий parquet (НЕ качати з HuggingFace!)
⚠️ Репозиторій `RohanRamesh/faceforensics-images` — це imagefolder з тисячами
окремих JPG. І `snapshot_download`, і `load_dataset` тягнуть усі картинки,
анонімно ловлять **HTTP 429** і будуються **годинами**. Не роби цього.

**Натомість завантаж локальний parquet, який уже є у проєкті:**
`dataset/ff-images/data/test-00000-of-00001.parquet` (~303 MB, з колонкою `label_text`).

1. Kaggle → **New Dataset** → перетягни ЛИШЕ цей `.parquet` → назви `ff-test-parquet` → Create.
2. У notebook → **Add Input** → додай `ff-test-parquet`.
3. Клітинка, що кладе файл туди, де його чекає `evaluate.py`:
```python
import os, glob, shutil
os.makedirs("dataset/ff-images/data", exist_ok=True)
src = glob.glob("/kaggle/input/**/test-*.parquet", recursive=True)[0]
shutil.copy(src, "dataset/ff-images/data/test-00000-of-00001.parquet")
print("OK:", src, "->", os.listdir("dataset/ff-images/data"))
```

## Клітинка 5 — запустити оцінку на GPU
```python
!python evaluate.py
```
Пройде по `cnn, cnn_small, fourier, fourier_cnn, vit` (+ `cnn_lstm`/`lstm`, якщо є відео-дані).
На GPU це **~1–3 хв на модель**.

## Клітинка 6 — побудувати таблицю та графіки
```python
!python compare_results.py
from IPython.display import Image, display
for p in ["results/metrics_comparison.png",
          "results/confusion_matrices.png",
          "results/roc_curves.png"]:
    if os.path.exists(p): display(Image(p))
```

---

## Крок 4. Забрати результати

Усе зберігається в `/kaggle/working/cursova/results/`:
- `comparison.json` — Accuracy / F1 / ROC-AUC по моделях
- `metrics_comparison.png`, `confusion_matrices.png`, `roc_curves.png`

Праворуч у Notebook → вкладка **Output / Data** → завантаж `results/` собі.
Або **Save Version** (commit) — результати збережуться разом із notebook.

---

## Часті проблеми

| Симптом | Причина / рішення |
|---------|-------------------|
| `snapshot_download` висить/падає | Internet вимкнено → увімкни в Settings |
| `CUDA: False` | Accelerator не GPU → обери T4/P100 і перезапусти сесію |
| `Checkpoint not found` | у ZIP не потрапила папка `checkpoints/` з канонічними `*_best.pt` |
| `cnn_lstm`/`lstm` skip | немає відео-датасету — це нормально, фото-метрики не залежать від них |
| `FileNotFoundError ...parquet` | не виконано Клітинку 4, або інший шлях — перевір `dataset/ff-images/data` |

---

## Лише фото-моделі (рекомендовано для курсової)
Для порівняльної таблиці достатньо 5 фото-моделей — відео-датасет качати не треба.
`evaluate.py` сам пропустить `cnn_lstm`/`lstm` без даних, помилки не буде.
