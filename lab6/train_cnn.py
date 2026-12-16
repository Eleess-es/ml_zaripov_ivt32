"""
Лабораторная работа N6. Свёрточная нейронная сеть (CNN) на Keras.

Датасет: Fashion-MNIST (Zalando Research) — 70 000 изображений одежды 28x28:
  * 60 000 — обучающая выборка;
  * 10 000 — контрольная (тестовая) выборка.

Программа:
  1) загружает датасет (при первом запуске скачивает его);
  2) создаёт свёрточную нейросеть;
  3) обучает её на обучающей выборке;
  4) сохраняет модель в файл model/fashion_cnn.keras;
  5) дополнительно делает выборку изображений из тестового набора
     (папка samples/) — её можно использовать для проверки классификатора
     программой predict.py.

Запуск:
    python train_cnn.py                 # полное обучение (12 эпох)
    python train_cnn.py --epochs 5      # быстрое обучение
    python train_cnn.py --train-limit 12000   # обучение на части выборки
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
from pathlib import Path

# Меньше служебных сообщений TensorFlow
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

# Корректный вывод русских символов в консоли Windows
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

import numpy as np

import matplotlib

matplotlib.use("Agg")  # без открытия окна: графики сохраняются в файлы
import matplotlib.pyplot as plt

import keras
from keras import layers
from PIL import Image

# Названия классов Fashion-MNIST (порядок соответствует меткам 0..9)
CLASS_NAMES = [
    "T-shirt/top",  # 0
    "Trouser",      # 1
    "Pullover",     # 2
    "Dress",        # 3
    "Coat",         # 4
    "Sandal",       # 5
    "Shirt",        # 6
    "Sneaker",      # 7
    "Bag",          # 8
    "Ankle boot",   # 9
]

BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "model"
SAMPLES_DIR = BASE_DIR / "samples"
MODEL_PATH = MODEL_DIR / "fashion_cnn.keras"


def load_dataset(train_limit: int = 0):
    """Загружает Fashion-MNIST и приводит данные к виду, удобному для CNN."""
    (x_train, y_train), (x_test, y_test) = keras.datasets.fashion_mnist.load_data()

    if train_limit and train_limit < len(x_train):
        # стратифицированная подвыборка: примерно поровну объектов каждого класса
        rng = np.random.default_rng(42)
        per_class = max(1, train_limit // len(CLASS_NAMES))
        chosen = []
        for label in range(len(CLASS_NAMES)):
            idx = np.flatnonzero(y_train == label)
            chosen.append(rng.choice(idx, size=min(per_class, len(idx)), replace=False))
        idx = np.concatenate(chosen)
        rng.shuffle(idx)
        x_train, y_train = x_train[idx], y_train[idx]

    # (N, 28, 28) -> (N, 28, 28, 1), значения в диапазоне [0, 1]
    x_train = x_train.astype("float32")[..., np.newaxis] / 255.0
    x_test = x_test.astype("float32")[..., np.newaxis] / 255.0

    return (x_train, y_train), (x_test, y_test)


def build_model() -> keras.Model:
    """Создаёт свёрточную нейронную сеть для классификации 10 классов."""
    model = keras.Sequential(
        [
            layers.Input(shape=(28, 28, 1), name="image"),

            # Лёгкая аугментация данных: работает только при обучении
            layers.RandomFlip("horizontal", name="aug_flip"),
            layers.RandomRotation(0.04, name="aug_rotate"),
            layers.RandomZoom(0.05, name="aug_zoom"),

            # Свёрточный блок 1
            layers.Conv2D(32, (3, 3), padding="same", use_bias=False),
            layers.BatchNormalization(),
            layers.Activation("relu"),
            layers.MaxPooling2D((2, 2)),

            # Свёрточный блок 2
            layers.Conv2D(64, (3, 3), padding="same", use_bias=False),
            layers.BatchNormalization(),
            layers.Activation("relu"),
            layers.MaxPooling2D((2, 2)),

            # Свёрточный блок 3
            layers.Conv2D(64, (3, 3), padding="same", use_bias=False),
            layers.BatchNormalization(),
            layers.Activation("relu"),

            layers.Flatten(),
            layers.Dense(128, activation="relu"),
            layers.Dropout(0.4),
            layers.Dense(len(CLASS_NAMES), activation="softmax", name="probabilities"),
        ],
        name="fashion_cnn",
    )
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=1e-3),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def save_history_plot(history: keras.callbacks.History, path: Path) -> None:
    """Сохраняет графики точности и потерь по эпохам."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4))

    ax1.plot(history.history["accuracy"], label="обучение")
    ax1.plot(history.history["val_accuracy"], label="валидация")
    ax1.set_title("Точность (accuracy)")
    ax1.set_xlabel("эпоха")
    ax1.set_ylabel("доля верных ответов")
    ax1.grid(alpha=0.3)
    ax1.legend()

    ax2.plot(history.history["loss"], label="обучение")
    ax2.plot(history.history["val_loss"], label="валидация")
    ax2.set_title("Потери (loss)")
    ax2.set_xlabel("эпоха")
    ax2.set_ylabel("значение функции потерь")
    ax2.grid(alpha=0.3)
    ax2.legend()

    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def save_samples(x_test: np.ndarray, y_test: np.ndarray, per_class: int = 3) -> int:
    """
    Делает выборку из тестового набора: по per_class картинок каждого класса.
    Раскладывает их по папкам samples/<класс>/<номер>.png, чтобы predict.py
    мог проверить точность на этой выборке (режим --dir samples).
    """
    if SAMPLES_DIR.exists():
        shutil.rmtree(SAMPLES_DIR)
    SAMPLES_DIR.mkdir(parents=True)

    rng = np.random.default_rng(7)
    saved = 0
    grid_rows, grid_cols = len(CLASS_NAMES), per_class

    fig, axes = plt.subplots(
        grid_rows, grid_cols, figsize=(grid_cols * 1.5, grid_rows * 1.5)
    )
    axes = np.asarray(axes).reshape(grid_rows, grid_cols)

    for label, name in enumerate(CLASS_NAMES):
        safe_name = name.replace("/", "-")
        class_dir = SAMPLES_DIR / safe_name
        class_dir.mkdir()

        indices = np.flatnonzero(y_test == label)
        chosen = rng.choice(indices, size=per_class, replace=False)

        for j, idx in enumerate(chosen):
            image = (x_test[idx, :, :, 0] * 255).astype(np.uint8)
            Image.fromarray(image, mode="L").save(class_dir / f"{idx:05d}.png")
            saved += 1

            ax = axes[label, j]
            ax.imshow(image, cmap="gray")
            ax.set_title(name if j == 0 else "", fontsize=8, loc="left")
            ax.axis("off")

    fig.suptitle("Выборка из тестового набора Fashion-MNIST", fontsize=12)
    fig.tight_layout()
    fig.savefig(SAMPLES_DIR / "preview.png", dpi=130)
    plt.close(fig)

    return saved


def main() -> None:
    parser = argparse.ArgumentParser(description="Обучение CNN на Fashion-MNIST")
    parser.add_argument("--epochs", type=int, default=12, help="число эпох (по умолчанию 12)")
    parser.add_argument("--batch-size", type=int, default=128, help="размер мини-батча")
    parser.add_argument(
        "--train-limit",
        type=int,
        default=0,
        help="ограничить обучающую выборку N объектами (0 — использовать все 60000)",
    )
    parser.add_argument("--val-size", type=int, default=5000, help="размер валидационной выборки")
    parser.add_argument("--samples-per-class", type=int, default=3, help="картинок каждого класса в samples/")
    args = parser.parse_args()

    keras.utils.set_random_seed(42)

    MODEL_DIR.mkdir(exist_ok=True)

    print("=" * 70)
    print("1. Загрузка датасета Fashion-MNIST")
    print("=" * 70)
    (x_train, y_train), (x_test, y_test) = load_dataset(args.train_limit)
    print(f"   Обучающая выборка: {x_train.shape}, метки: {y_train.shape}")
    print(f"   Тестовая выборка : {x_test.shape}, метки: {y_test.shape}")
    print(f"   Классы: {', '.join(CLASS_NAMES)}")

    # Отдельная валидационная часть — тестовая выборка остаётся «невидимой»
    x_val, y_val = x_train[-args.val_size:], y_train[-args.val_size:]
    x_fit, y_fit = x_train[:-args.val_size], y_train[:-args.val_size]
    print(f"   Обучение: {len(x_fit)}, валидация: {len(x_val)}")

    print()
    print("=" * 70)
    print("2. Создание модели свёрточной сети")
    print("=" * 70)
    model = build_model()
    model.summary()

    print()
    print("=" * 70)
    print("3. Обучение")
    print("=" * 70)
    callbacks = [
        keras.callbacks.ModelCheckpoint(
            MODEL_PATH, monitor="val_accuracy", save_best_only=True, verbose=1
        ),
        keras.callbacks.EarlyStopping(
            monitor="val_accuracy", patience=4, restore_best_weights=True, verbose=1
        ),
        keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss", factor=0.5, patience=2, min_lr=1e-5, verbose=1
        ),
    ]

    history = model.fit(
        x_fit,
        y_fit,
        batch_size=args.batch_size,
        epochs=args.epochs,
        validation_data=(x_val, y_val),
        callbacks=callbacks,
        verbose=2,
    )

    # Гарантируем, что в файл попали лучшие веса (а не последние)
    model = keras.models.load_model(MODEL_PATH)

    print()
    print("=" * 70)
    print("4. Оценка на тестовой выборке")
    print("=" * 70)
    test_loss, test_acc = model.evaluate(x_test, y_test, batch_size=256, verbose=0)
    print(f"   Потери на тесте : {test_loss:.4f}")
    print(f"   Точность на тесте: {test_acc:.4f} ({test_acc * 100:.2f} %)")

    # Сохраняем метрики и имена классов рядом с моделью
    (MODEL_DIR / "class_names.json").write_text(
        json.dumps(CLASS_NAMES, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    metrics = {
        "dataset": "Fashion-MNIST",
        "test_loss": float(test_loss),
        "test_accuracy": float(test_acc),
        "epochs_run": len(history.history["loss"]),
        "train_size": int(len(x_fit)),
        "val_size": int(len(x_val)),
        "test_size": int(len(x_test)),
    }
    (MODEL_DIR / "metrics.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    save_history_plot(history, MODEL_DIR / "training_history.png")
    print(f"   График обучения сохранён: {MODEL_DIR / 'training_history.png'}")

    print()
    print("=" * 70)
    print("5. Выборка изображений для проверки классификатора")
    print("=" * 70)
    saved = save_samples(x_test, y_test, per_class=args.samples_per_class)
    print(f"   Сохранено {saved} изображений в {SAMPLES_DIR}")
    print(f"   Сводная картинка: {SAMPLES_DIR / 'preview.png'}")

    print()
    print("=" * 70)
    print("Готово!")
    print(f"Модель: {MODEL_PATH}")
    print("Проверка точности:  python predict.py --test")
    print("Проверка выборки:   python predict.py --dir samples")
    print("Проверка картинки:  python predict.py --image samples/Bag/00042.png")
    print("Графический режим:  python predict.py --gui")
    print("=" * 70)


if __name__ == "__main__":
    main()
