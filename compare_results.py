"""
Побудова порівняльних графіків за збереженими результатами оцінювання.

Запуск:
    python compare_results.py

Читає:  results/comparison.json        (метрики + матриці помилок)
        results/<model>_raw.json       (сирі передбачення для ROC-кривих)
        results/<model>_history.json    (історія навчання, якщо є)

Зберігає у каталог результатів (PNG, 200 dpi):
        metrics_comparison.png          — стовпчикова діаграма метрик
        confusion_matrices_best.png     — матриці помилок найкращих моделей
        roc_curves.png                  — ROC-криві
        training_curves.png             — криві навчання (якщо є історія)

Збереження на Kaggle
--------------------
За замовчуванням графіки зберігаються у config.results_dir. Щоб зберегти їх
у вихідний каталог Kaggle (доступний для завантаження після запуску ноутбука),
задайте змінну середовища перед запуском:

    import os
    os.environ["RESULTS_DIR"] = "/kaggle/working/results"

Усе, що лежить під /kaggle/working, автоматично потрапляє у вихідні файли.
"""

import json
import os

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from sklearn.metrics import roc_curve

from config import config

# ---------------------------------------------------------------------------
# Загальні налаштування оформлення
# ---------------------------------------------------------------------------

# DejaVu Sans (типовий шрифт matplotlib) підтримує кирилицю — підписи коректні.
plt.rcParams.update({
    "figure.dpi": 110,
    "savefig.dpi": 200,
    "savefig.bbox": "tight",
    "font.size": 11,
    "axes.titlesize": 14,
    "axes.titleweight": "bold",
    "axes.labelsize": 12,
    "axes.grid": True,
    "grid.alpha": 0.25,
})

# Кольори та читабельні назви моделей
COLORS = {
    "cnn":         "#4C72B0",
    "cnn_small":   "#8172B3",
    "fourier":     "#DD8452",
    "fourier_cnn": "#C44E52",
    "vit":         "#937860",
    "cnn_lstm":    "#55A868",
    "lstm":        "#64B5CD",
}

DISPLAY = {
    "cnn":         "CNN",
    "cnn_small":   "CNN-Small",
    "fourier":     "Fourier",
    "fourier_cnn": "Fourier+CNN",
    "vit":         "ViT",
    "cnn_lstm":    "CNN+LSTM",
    "lstm":        "LSTM",
}

# Порядок відображення моделей зображень.
PLOT_MODELS = ("cnn", "cnn_small", "fourier", "fourier_cnn", "vit")

# Матриці помилок будуються лише для найкращих моделей (за метриками).
BEST_MODELS = ("fourier_cnn", "vit", "cnn")

METRIC_KEYS = ["accuracy", "f1_score", "roc_auc"]
METRIC_LABELS = ["Accuracy", "F1-score", "ROC-AUC"]


def load_json(path: str) -> dict:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def name(model: str) -> str:
    return DISPLAY.get(model, model.upper())


def ordered(results: dict, order=PLOT_MODELS):
    """Повертає список моделей у заданому порядку, лише наявні в результатах."""
    return [m for m in order if m in results]


# ---------------------------------------------------------------------------
# Графік 1: стовпчикова діаграма метрик
# ---------------------------------------------------------------------------

def plot_metrics(results: dict, save_dir: str):
    models = ordered(results)
    if not models:
        print("Немає моделей для діаграми метрик — пропущено.")
        return

    x = np.arange(len(METRIC_LABELS))
    n = len(models)
    width = 0.8 / n

    fig, ax = plt.subplots(figsize=(11, 6.5))

    for i, model in enumerate(models):
        vals = [results[model].get(k, 0) for k in METRIC_KEYS]
        offset = (i - (n - 1) / 2) * width
        bars = ax.bar(x + offset, vals, width, label=name(model),
                      color=COLORS.get(model), edgecolor="white", linewidth=0.6)
        # Підписи значень розміщуємо вертикально — це повністю усуває
        # перекриття між сусідніми стовпчиками з близькими значеннями.
        for bar, val in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width() / 2, val + 0.012,
                    f"{val:.3f}", ha="center", va="bottom",
                    fontsize=8, rotation=90)

    ax.set_xticks(x)
    ax.set_xticklabels(METRIC_LABELS)
    ax.set_ylabel("Значення метрики")
    ax.set_ylim(0, 1.18)
    ax.set_title("Порівняння моделей для зображень за метриками")
    ax.legend(title="Модель", ncol=n, loc="upper center",
              bbox_to_anchor=(0.5, -0.08), frameon=False)
    ax.grid(axis="x", visible=False)

    path = os.path.join(save_dir, "metrics_comparison.png")
    fig.savefig(path)
    plt.close(fig)
    print(f"Збережено: {path}")


# ---------------------------------------------------------------------------
# Графік 2: матриці помилок найкращих моделей
# ---------------------------------------------------------------------------

def plot_confusion_matrices(results: dict, save_dir: str):
    models = ordered(results, BEST_MODELS)
    if not models:
        print("Немає найкращих моделей для матриць помилок — пропущено.")
        return

    n = len(models)
    fig, axes = plt.subplots(1, n, figsize=(4.4 * n, 4.2))
    if n == 1:
        axes = [axes]

    labels = ["Реальне", "Фейк"]

    for ax, model in zip(axes, models):
        cm = np.array(results[model]["confusion_matrix"], dtype=float)
        # Анотація: кількість + частка у межах істинного класу (по рядку).
        row_sums = cm.sum(axis=1, keepdims=True)
        perc = np.divide(cm, row_sums, out=np.zeros_like(cm), where=row_sums != 0)
        annot = np.empty_like(cm, dtype=object)
        for r in range(cm.shape[0]):
            for c in range(cm.shape[1]):
                annot[r, c] = f"{int(cm[r, c]):,}\n{perc[r, c] * 100:.1f}%".replace(",", " ")

        sns.heatmap(cm, annot=annot, fmt="", cmap="Blues", cbar=False, ax=ax,
                    xticklabels=labels, yticklabels=labels,
                    linewidths=0.5, linecolor="white",
                    annot_kws={"fontsize": 10})
        ax.set_title(name(model))
        ax.set_xlabel("Передбачено")
        ax.set_ylabel("Істинний клас")

    fig.suptitle("Матриці помилок найкращих моделей", fontsize=14, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    path = os.path.join(save_dir, "confusion_matrices_best.png")
    fig.savefig(path)
    plt.close(fig)
    print(f"Збережено: {path}")


# ---------------------------------------------------------------------------
# Графік 3: ROC-криві
# ---------------------------------------------------------------------------

def plot_roc_curves(results: dict, read_dir: str, save_dir: str):
    fig, ax = plt.subplots(figsize=(7.5, 7))
    found = False

    for model in ordered(results):
        raw_path = os.path.join(read_dir, f"{model}_raw.json")
        if not os.path.exists(raw_path):
            continue
        data = load_json(raw_path)
        fpr, tpr, _ = roc_curve(data["true_labels"], data["probabilities"])
        auc = data.get("roc_auc", results[model].get("roc_auc", 0))
        ax.plot(fpr, tpr, lw=2.2, color=COLORS.get(model),
                label=f"{name(model)} (AUC = {auc:.3f})")
        found = True

    if not found:
        print("Немає сирих передбачень (*_raw.json) — ROC-криві пропущено.")
        plt.close(fig)
        return

    ax.plot([0, 1], [0, 1], "k--", alpha=0.4, lw=1, label="Випадкове вгадування")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.02)
    ax.set_xlabel("Частка хибнопозитивних (FPR)")
    ax.set_ylabel("Частка істиннопозитивних (TPR)")
    ax.set_title("ROC-криві моделей для зображень")
    ax.legend(loc="lower right", frameon=True)
    ax.set_aspect("equal", adjustable="box")

    path = os.path.join(save_dir, "roc_curves.png")
    fig.savefig(path)
    plt.close(fig)
    print(f"Збережено: {path}")


# ---------------------------------------------------------------------------
# Графік 4: криві навчання (loss + F1 за епохами)
# ---------------------------------------------------------------------------

def plot_training_curves(results: dict, read_dir: str, save_dir: str):
    histories = {}
    for model in ordered(results):
        hist_path = os.path.join(read_dir, f"{model}_history.json")
        if os.path.exists(hist_path):
            histories[model] = load_json(hist_path)

    if not histories:
        print("Немає історії навчання (*_history.json) — криві навчання пропущено.")
        return

    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))

    for model, hist in histories.items():
        epochs = [r["epoch"] for r in hist]
        axes[0].plot(epochs, [r["val_loss"] for r in hist],
                     label=name(model), color=COLORS.get(model), marker="o", ms=4)
        axes[1].plot(epochs, [r["val_f1"] for r in hist],
                     label=name(model), color=COLORS.get(model), marker="o", ms=4)

    for ax, title, ylabel in zip(
        axes,
        ["Валідаційна функція втрат за епохами", "Валідаційна F1-міра за епохами"],
        ["Loss", "F1-score"],
    ):
        ax.set_xlabel("Епоха")
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.legend(frameon=False)

    fig.tight_layout()
    path = os.path.join(save_dir, "training_curves.png")
    fig.savefig(path)
    plt.close(fig)
    print(f"Збережено: {path}")


# ---------------------------------------------------------------------------
# Головна функція
# ---------------------------------------------------------------------------

def resolve_save_dir() -> str:
    """Каталог для збереження. На Kaggle задайте env RESULTS_DIR=/kaggle/working/results."""
    save_dir = os.environ.get("RESULTS_DIR", config.results_dir)
    os.makedirs(save_dir, exist_ok=True)
    return save_dir


def main():
    read_dir = config.results_dir            # звідки читаємо результати evaluate.py
    save_dir = resolve_save_dir()             # куди зберігаємо PNG (env RESULTS_DIR)
    comparison_path = os.path.join(read_dir, "comparison.json")
    if not os.path.exists(comparison_path):
        print(f"Файл '{comparison_path}' не знайдено. Спершу запустіть evaluate.py.")
        return

    results = load_json(comparison_path)

    print("\n=== Зведення результатів ===")
    print(f"{'Модель':<14}{'Accuracy':>10}{'F1-score':>10}{'ROC-AUC':>10}")
    print("-" * 44)
    for model in ordered(results):
        r = results[model]
        print(f"{name(model):<14}{r['accuracy']:>10.4f}"
              f"{r['f1_score']:>10.4f}{r['roc_auc']:>10.4f}")

    plot_metrics(results, save_dir)
    plot_confusion_matrices(results, save_dir)
    plot_roc_curves(results, read_dir, save_dir)
    plot_training_curves(results, read_dir, save_dir)

    print(f"\nУсі графіки збережено у '{os.path.abspath(save_dir)}/'")


if __name__ == "__main__":
    main()
