"""
Лабораторная работа N6. Проверка обученного классификатора Fashion-MNIST.

Программа загружает модель из файла и позволяет проверить её точность
разными способами:

    python predict.py --test                 # точность на тестовой выборке (10000 картинок)
    python predict.py --test --limit 1000    # то же на части выборки
    python predict.py --dir samples          # точность на папке с выборкой (класс = имя папки)
    python predict.py --dir my_photos        # точность на своей папке
    python predict.py --image photo.jpg      # классифицировать один файл
    python predict.py --gui                  # графическое окно: выбор файла/папки, точность
    python predict.py                        # интерактивный режим (ввод пути к файлу/папке)

Поддерживаются изображения PNG, JPG, BMP, GIF, WEBP, TIFF.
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
from PIL import Image, ImageOps
import keras

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_MODEL = BASE_DIR / "model" / "fashion_cnn.keras"

CLASS_NAMES = [
    "T-shirt/top",
    "Trouser",
    "Pullover",
    "Dress",
    "Coat",
    "Sandal",
    "Shirt",
    "Sneaker",
    "Bag",
    "Ankle boot",
]

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".gif", ".webp", ".tif", ".tiff"}
IMG_SIZE = 28


# --------------------------------------------------------------------------
# Загрузка модели и вспомогательные функции
# --------------------------------------------------------------------------
def load_class_names(model_path: Path) -> list[str]:
    """Читает имена классов из class_names.json рядом с моделью."""
    path = Path(model_path).with_name("class_names.json")
    if path.exists():
        try:
            names = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(names, list) and len(names) == 10:
                return [str(n) for n in names]
        except (OSError, json.JSONDecodeError):
            pass
    return CLASS_NAMES


def load_model(model_path: Path) -> keras.Model:
    if not Path(model_path).exists():
        sys.exit(
            f"Файл модели не найден: {model_path}\n"
            "Сначала обучите модель:  python train_cnn.py"
        )
    return keras.models.load_model(model_path)


def preprocess_image(path: Path, invert: str = "auto", crop: bool = True) -> np.ndarray:
    """
    Приводит произвольное изображение к формату Fashion-MNIST (28x28, [0,1]).

    * переводит в оттенки серого;
    * при необходимости инвертирует (в Fashion-MNIST предмет светлый на тёмном фоне);
    * обрезает по границам объекта и выравнивает до квадрата;
    * масштабирует до 28x28.
    """
    image = ImageOps.exif_transpose(Image.open(path)).convert("L")
    array = np.asarray(image, dtype=np.float32) / 255.0

    if invert == "auto":
        border = np.concatenate(
            [array[0, :], array[-1, :], array[:, 0], array[:, -1]]
        )
        do_invert = float(border.mean()) > 0.5
    else:
        do_invert = invert == "yes"

    if do_invert:
        array = 1.0 - array

    # Крупные фотографии обрезаем по объекту, а готовые картинки 28x28 — нет
    if crop and max(array.shape) > 64:
        array = _crop_object(array)

    image = Image.fromarray((np.clip(array, 0, 1) * 255).astype(np.uint8), mode="L")
    image = image.resize((IMG_SIZE, IMG_SIZE), Image.LANCZOS)
    array = np.asarray(image, dtype=np.float32) / 255.0
    return array[..., np.newaxis]


def _crop_object(
    array: np.ndarray, threshold: float = 0.12, margin: float = 0.08
) -> np.ndarray:
    """Обрезает изображение по границам объекта и дополняет до квадрата."""
    mask = array > threshold
    if not mask.any():
        return array

    ys, xs = np.where(mask)
    y0, y1 = int(ys.min()), int(ys.max())
    x0, x1 = int(xs.min()), int(xs.max())

    height, width = y1 - y0 + 1, x1 - x0 + 1
    # Небольшой отступ, чтобы объект не занимал весь кадр (как в Fashion-MNIST)
    side = int(round(max(height, width) * (1.0 + 2.0 * margin)))

    cy, cx = (y0 + y1) // 2, (x0 + x1) // 2
    y0 = max(0, cy - side // 2)
    x0 = max(0, cx - side // 2)

    cropped = array[y0 : y0 + side, x0 : x0 + side]
    if cropped.shape != (side, side):
        padded = np.zeros((side, side), dtype=array.dtype)
        padded[: cropped.shape[0], : cropped.shape[1]] = cropped
        cropped = padded
    return cropped


def predict_arrays(model: keras.Model, arrays: np.ndarray) -> np.ndarray:
    """Возвращает матрицу вероятностей (N, 10)."""
    return model.predict(arrays, batch_size=256, verbose=0)


def format_prob_bar(probability: float, width: int = 20) -> str:
    filled = int(round(probability * width))
    return "█" * filled + "·" * (width - filled)


def print_probabilities(
    probs: np.ndarray, class_names: list[str], top: int = 3, log=print
) -> None:
    order = np.argsort(probs)[::-1][:top]
    for place, idx in enumerate(order, start=1):
        log(
            f"  {place}. {class_names[idx]:<12} {probs[idx] * 100:6.2f} %  "
            f"{format_prob_bar(float(probs[idx]))}"
        )


# --------------------------------------------------------------------------
# Оценка точности: тестовая выборка Fashion-MNIST
# --------------------------------------------------------------------------
def evaluate_test(
    model: keras.Model,
    class_names: list[str],
    limit: int = 0,
    log=print,
) -> dict:
    log("Загрузка тестовой выборки Fashion-MNIST...")
    (_, _), (x_test, y_test) = keras.datasets.fashion_mnist.load_data()

    if limit and limit < len(x_test):
        x_test, y_test = x_test[:limit], y_test[:limit]

    x = x_test.astype("float32")[..., np.newaxis] / 255.0
    probs = predict_arrays(model, x)
    predictions = probs.argmax(axis=1)

    report = build_report(y_test, predictions, probs, class_names, log=log)
    report["source"] = "Fashion-MNIST test split"
    return report


# --------------------------------------------------------------------------
# Оценка точности: папка с изображениями
# --------------------------------------------------------------------------
def _normalize_name(name: str) -> str:
    return name.lower().replace("_", "-").replace(" ", "-")


def _class_from_name(name: str, class_names: list[str]) -> int | None:
    """Ищет название класса внутри строки (имя папки или файла)."""
    normalized = _normalize_name(name)
    best: tuple[int, int] | None = None
    for index, class_name in enumerate(class_names):
        slug = _normalize_name(class_name.replace("/", "-"))
        if slug in normalized and (best is None or len(slug) > best[1]):
            best = (index, len(slug))
    return best[0] if best else None


def collect_labelled_images(root: Path, class_names: list[str]) -> list[tuple[Path, int]]:
    """
    Ищет изображения с известным классом:
      * samples/Bag/00001.png  — класс берётся из имени папки;
      * Bag_001.png            — класс берётся из имени файла.
    """
    pairs: list[tuple[Path, int]] = []
    for path in sorted(root.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in IMAGE_EXTENSIONS:
            continue
        label = _class_from_name(path.parent.name, class_names)
        if label is None:
            label = _class_from_name(path.stem, class_names)
        if label is not None:
            pairs.append((path, label))
    return pairs


def evaluate_dir(
    model: keras.Model,
    class_names: list[str],
    directory: Path,
    invert: str = "auto",
    crop: bool = True,
    errors_dir: Path | None = None,
    log=print,
) -> dict:
    directory = Path(directory)
    if not directory.is_dir():
        sys.exit(f"Папка не найдена: {directory}")

    pairs = collect_labelled_images(directory, class_names)
    if not pairs:
        sys.exit(
            f"В папке {directory} не найдено изображений с известным классом.\n"
            "Разложите файлы по подпапкам с именами классов, например:\n"
            "  my_photos/Bag/1.png\n"
            "  my_photos/Sneaker/2.jpg"
        )

    log(f"Найдено изображений: {len(pairs)}")
    log("Классификация...")

    arrays = np.stack([preprocess_image(path, invert, crop) for path, _ in pairs])
    probs = predict_arrays(model, arrays)
    predictions = probs.argmax(axis=1)
    true_labels = np.array([label for _, label in pairs])

    report = build_report(true_labels, predictions, probs, class_names, log=log)
    report["source"] = str(directory)

    if errors_dir is not None:
        errors_dir = Path(errors_dir)
        errors_dir.mkdir(parents=True, exist_ok=True)
        count = 0
        for (path, _), true_label, prediction in zip(pairs, true_labels, predictions):
            if true_label != prediction:
                name = (
                    f"{class_names[true_label]}__pred_{class_names[prediction]}"
                    f"__{path.name}"
                )
                shutil.copy2(path, errors_dir / name.replace("/", "-"))
                count += 1
        log(f"Ошибочные изображения сохранены в {errors_dir}: {count}")

    return report


# --------------------------------------------------------------------------
# Отчёт: точность, полнота по классам, матрица ошибок
# --------------------------------------------------------------------------
def build_report(
    true_labels: np.ndarray,
    predictions: np.ndarray,
    probs: np.ndarray,
    class_names: list[str],
    log=print,
) -> dict:
    n_classes = len(class_names)
    total = len(true_labels)
    correct = int((true_labels == predictions).sum())
    accuracy = correct / total if total else 0.0

    confusion = np.zeros((n_classes, n_classes), dtype=int)
    for true_label, prediction in zip(true_labels, predictions):
        confusion[int(true_label), int(prediction)] += 1

    log("")
    log("=" * 62)
    log(f"Изображений: {total}")
    log(f"Верно      : {correct}")
    log(f"ТОЧНОСТЬ   : {accuracy * 100:.2f} %")
    log("=" * 62)

    log("")
    log("Точность по классам:")
    per_class = {}
    for index, name in enumerate(class_names):
        count = int(confusion[index].sum())
        right = int(confusion[index, index])
        value = right / count if count else 0.0
        per_class[name] = {"total": count, "correct": right, "accuracy": value}
        log(f"  {name:<12} {right:>5}/{count:<5} {value * 100:6.2f} %")

    log("")
    log("Матрица ошибок (строка — истинный класс, столбец — предсказание):")
    header = "      " + "".join(f"{i:>6}" for i in range(n_classes))
    log(header)
    for index, name in enumerate(class_names):
        row = "".join(f"{value:>6}" for value in confusion[index])
        log(f"  {index:>2}  {row}")
    log("")
    for index, name in enumerate(class_names):
        log(f"  {index:>2} = {name}")

    worst = sorted(
        (
            (name, data["accuracy"], data["total"])
            for name, data in per_class.items()
            if data["total"] > 0
        ),
        key=lambda item: item[1],
    )[:3]
    if worst and worst[0][1] < 1.0:
        log("")
        log("Хуже всего распознаются:")
        for name, value, count in worst:
            log(f"  {name:<12} {value * 100:6.2f} % (из {count})")

    return {
        "total": total,
        "correct": correct,
        "accuracy": accuracy,
        "per_class": per_class,
        "confusion_matrix": confusion.tolist(),
    }


# --------------------------------------------------------------------------
# Классификация одного изображения
# --------------------------------------------------------------------------
def classify_image(
    model: keras.Model,
    class_names: list[str],
    path: Path,
    invert: str = "auto",
    crop: bool = True,
    top: int = 3,
    log=print,
) -> np.ndarray:
    array = preprocess_image(path, invert, crop)[np.newaxis, ...]
    probs = predict_arrays(model, array)[0]
    prediction = int(probs.argmax())

    log("")
    log(f"Файл: {path}")
    true_label = _class_from_name(path.parent.name, class_names)
    if true_label is not None:
        mark = "верно" if true_label == prediction else "ОШИБКА"
        log(f"Истинный класс: {class_names[true_label]}  ({mark})")

    log(f"Предсказано   : {class_names[prediction]} "
        f"(уверенность {probs[prediction] * 100:.2f} %)")
    log(f"Топ-{top}:")
    print_probabilities(probs, class_names, top=top, log=log)
    return probs


# --------------------------------------------------------------------------
# Интерактивный режим
# --------------------------------------------------------------------------
def interactive(model: keras.Model, class_names: list[str], args) -> None:
    print()
    print("Интерактивный режим проверки классификатора.")
    print("Введите путь к изображению или к папке с выборкой.")
    print("Команды: 'test' — точность на тестовой выборке, 'q' — выход.")
    print()

    while True:
        try:
            raw = input("Путь> ").strip().strip('"')
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not raw:
            continue
        if raw.lower() in {"q", "quit", "exit", "выход"}:
            break
        if raw.lower() == "test":
            evaluate_test(model, class_names, limit=args.limit)
            continue

        path = Path(raw)
        if path.is_dir():
            evaluate_dir(
                model, class_names, path,
                invert=args.invert, crop=not args.no_crop,
                errors_dir=args.errors_dir,
            )
        elif path.is_file():
            classify_image(
                model, class_names, path,
                invert=args.invert, crop=not args.no_crop, top=args.top,
            )
        else:
            print("Путь не найден. Попробуйте ещё раз.")


# --------------------------------------------------------------------------
# Графический режим (tkinter)
# --------------------------------------------------------------------------
def run_gui(model: keras.Model, class_names: list[str], args) -> None:
    import tkinter as tk
    from tkinter import filedialog, messagebox
    from PIL import ImageTk

    root = tk.Tk()
    root.title("Fashion-MNIST — проверка классификатора")
    root.geometry("900x600")
    root.minsize(760, 520)

    left = tk.Frame(root, padx=10, pady=10)
    left.pack(side="left", fill="y")

    tk.Label(left, text="Изображение", font=("Segoe UI", 11, "bold")).pack()
    canvas = tk.Canvas(left, width=300, height=300, bg="#202020", highlightthickness=0)
    canvas.pack(pady=8)

    info = tk.Label(left, text="Откройте файл или папку", wraplength=300, justify="center")
    info.pack()

    right = tk.Frame(root, padx=10, pady=10)
    right.pack(side="right", fill="both", expand=True)

    tk.Label(right, text="Результат", font=("Segoe UI", 11, "bold")).pack(anchor="w")
    text = tk.Text(right, wrap="word", font=("Consolas", 10), height=24)
    text.pack(fill="both", expand=True, pady=8)

    def write(message: str) -> None:
        text.insert("end", message + "\n")
        text.see("end")
        root.update_idletasks()

    def clear() -> None:
        text.delete("1.0", "end")

    def show_image(path: Path) -> None:
        try:
            clear()
            preview = ImageOps.exif_transpose(Image.open(path)).convert("RGB")
            preview.thumbnail((300, 300))
            photo = ImageTk.PhotoImage(preview)
            canvas.delete("all")
            canvas.create_image(150, 150, image=photo)
            canvas.image = photo  # сохраняем ссылку

            info.config(text=str(path))
            classify_image(
                model, class_names, path,
                invert=args.invert, crop=not args.no_crop, top=10, log=write,
            )
        except Exception as error:  # noqa: BLE001 — показываем пользователю
            messagebox.showerror("Ошибка", f"Не удалось обработать файл:\n{error}")

    def open_file() -> None:
        filename = filedialog.askopenfilename(
            title="Выберите изображение",
            filetypes=[
                ("Изображения", "*.png *.jpg *.jpeg *.bmp *.gif *.webp *.tif *.tiff"),
                ("Все файлы", "*.*"),
            ],
        )
        if filename:
            show_image(Path(filename))

    def open_dir() -> None:
        directory = filedialog.askdirectory(title="Выберите папку с выборкой")
        if not directory:
            return
        try:
            clear()
            info.config(text=directory)
            root.config(cursor="watch")
            root.update_idletasks()
            evaluate_dir(
                model, class_names, Path(directory),
                invert=args.invert, crop=not args.no_crop,
                errors_dir=args.errors_dir, log=write,
            )
        except SystemExit as error:
            messagebox.showerror("Ошибка", str(error))
        except Exception as error:  # noqa: BLE001
            messagebox.showerror("Ошибка", f"Не удалось обработать папку:\n{error}")
        finally:
            root.config(cursor="")

    def check_test() -> None:
        try:
            clear()
            root.config(cursor="watch")
            root.update_idletasks()
            report = evaluate_test(model, class_names, limit=args.limit, log=write)
            messagebox.showinfo(
                "Точность на тестовой выборке",
                f"Проверено изображений: {report['total']}\n"
                f"Верных ответов: {report['correct']}\n"
                f"Точность: {report['accuracy'] * 100:.2f} %",
            )
        except Exception as error:  # noqa: BLE001
            messagebox.showerror("Ошибка", str(error))
        finally:
            root.config(cursor="")

    buttons = tk.Frame(left)
    buttons.pack(pady=10, fill="x")
    tk.Button(buttons, text="Открыть файл...", command=open_file).pack(fill="x", pady=2)
    tk.Button(buttons, text="Проверить папку...", command=open_dir).pack(fill="x", pady=2)
    tk.Button(buttons, text="Точность на тесте (10000)", command=check_test).pack(fill="x", pady=2)

    tk.Label(
        left,
        text="Можно проверить отдельную картинку\nили папку, где класс задан именем подпапки.",
        fg="#555",
        justify="center",
    ).pack(side="bottom", pady=6)

    root.mainloop()


# --------------------------------------------------------------------------
# Точка входа
# --------------------------------------------------------------------------
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Проверка классификатора Fashion-MNIST, обученного в train_cnn.py"
    )
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL, help="путь к файлу модели")
    parser.add_argument("--test", action="store_true", help="точность на тестовой выборке Fashion-MNIST")
    parser.add_argument("--dir", type=Path, help="папка с изображениями (класс = имя подпапки)")
    parser.add_argument("--image", type=Path, help="один файл изображения")
    parser.add_argument("--gui", action="store_true", help="графическое окно (tkinter)")
    parser.add_argument("--limit", type=int, default=0, help="ограничить число картинок теста")
    parser.add_argument("--top", type=int, default=3, help="сколько вероятностей показывать")
    parser.add_argument(
        "--invert", choices=["auto", "yes", "no"], default="auto",
        help="инвертировать ли изображение (auto — по светлому фону)",
    )
    parser.add_argument("--no-crop", action="store_true", help="не обрезать по границам объекта")
    parser.add_argument("--errors-dir", type=Path, help="куда сохранять ошибочно распознанные файлы")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    model = load_model(args.model)
    class_names = load_class_names(args.model)

    if args.gui:
        run_gui(model, class_names, args)
    elif args.test:
        evaluate_test(model, class_names, limit=args.limit)
    elif args.dir:
        evaluate_dir(
            model, class_names, args.dir,
            invert=args.invert, crop=not args.no_crop, errors_dir=args.errors_dir,
        )
    elif args.image:
        classify_image(
            model, class_names, args.image,
            invert=args.invert, crop=not args.no_crop, top=args.top,
        )
    else:
        interactive(model, class_names, args)


if __name__ == "__main__":
    main()
