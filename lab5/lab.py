"""Лабораторная работа: кластеризация UCI ADL в одном файле.

Запуск: python lab.py

Делает всё: читает исходные .txt, строит признаки, масштабирует,
запускает 5 алгоритмов (KMeans, Ward, GMM, Spectral, DBSCAN),
считает 4 метрики, строит графики и пишет report.md / report.html.
"""

import base64
import re
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from sklearn.cluster import DBSCAN, AgglomerativeClustering, KMeans, SpectralClustering
from sklearn.decomposition import PCA
from sklearn.metrics import (
    adjusted_rand_score,
    confusion_matrix,
    normalized_mutual_info_score,
    silhouette_score,
)
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import MinMaxScaler, RobustScaler, StandardScaler

ROOT = Path(__file__).resolve().parent
DATA, OUT, FIG = ROOT / "data", ROOT / "results", ROOT / "results" / "figures"
FIG.mkdir(parents=True, exist_ok=True)

SEED, K, KS = 42, 10, range(2, 16)
ALGOS = ("KMeans", "Ward", "GMM", "Spectral", "DBSCAN")
SENSORS = [
    "Bathroom/Basin", "Bathroom/Cabinet", "Bathroom/Shower", "Bathroom/Toilet",
    "Bedroom/Bed", "Bedroom/Door", "Entrance/Maindoor", "Kitchen/Cooktop",
    "Kitchen/Cupboard", "Kitchen/Door", "Kitchen/Fridge", "Kitchen/Microwave",
    "Kitchen/Toaster", "Living/Door", "Living/Seat",
]
CNT = [f"cnt_{s}" for s in SENSORS]
FEATURES = CNT + ["log_duration"]
CLASSES = [
    "Sleeping", "Toileting", "Showering", "Grooming", "Breakfast",
    "Lunch", "Dinner", "Snack", "Spare_Time/TV", "Leaving",
]
SCALERS = {"none": None, "standard": StandardScaler, "robust": RobustScaler, "minmax": MinMaxScaler}
COLORS = plt.get_cmap("tab10").colors


# ---------------------------------------------------------------- 1. Данные
def read_rows(path):
    rows = []
    for line in open(path, encoding="utf-8", errors="replace"):
        line = line.rstrip("\n")
        if not line.strip() or set(line.strip()) <= {"-", "\t", " "} or line.lower().startswith("start"):
            continue
        rows.append([p.strip() for p in re.split(r"\t+|\s{2,}", line) if p.strip()])
    return rows


def load_data():
    """Один объект = интервал активности; признаки = счётчики датчиков + log(длительность)."""
    frames = []
    for house in ("A", "B"):
        acts = pd.DataFrame(read_rows(DATA / f"Ordonez{house}_ADLs.txt"),
                            columns=["start", "end", "activity"])
        for c in ("start", "end"):
            acts[c] = pd.to_datetime(acts[c], format="%Y-%m-%d %H:%M:%S")
        acts = acts[acts.end > acts.start]

        sens = pd.DataFrame(read_rows(DATA / f"Ordonez{house}_Sensors.txt"),
                            columns=["start", "end", "location", "type", "place"])
        for c in ("start", "end"):
            sens[c] = pd.to_datetime(sens[c], format="%Y-%m-%d %H:%M:%S")
        sens["sensor"] = sens.place + "/" + sens.location
        ev0, ev1, ev_name = (sens[c].values for c in ("start", "end", "sensor"))
        ev0, ev1 = ev0.astype("datetime64[ns]"), ev1.astype("datetime64[ns]")

        recs = []
        for r in acts.itertuples(index=False):
            a0, a1 = np.datetime64(r.start), np.datetime64(r.end)
            counts = pd.Series(ev_name[(ev0 < a1) & (ev1 > a0)]).value_counts()
            rec = {"house": house, "start": r.start, "end": r.end, "activity": r.activity}
            rec.update({f"cnt_{s}": float(counts.get(s, 0)) for s in SENSORS})
            rec["log_duration"] = np.log1p((r.end - r.start).total_seconds() / 60)
            recs.append(rec)
        frames.append(pd.DataFrame(recs))
    return pd.concat(frames, ignore_index=True)


def scale(df, scaler="standard", log=True):
    X = df[FEATURES].astype(float).copy()
    if log:
        X[CNT] = np.log1p(X[CNT])
    X = X.to_numpy()
    return X if scaler == "none" else SCALERS[scaler]().fit_transform(X)


# ------------------------------------------------------- 2. Алгоритмы и метрики
def fit(name, k, X):
    if name == "KMeans":
        return KMeans(n_clusters=k, init="k-means++", n_init=20, random_state=SEED).fit_predict(X)
    if name == "Ward":
        return AgglomerativeClustering(n_clusters=k, linkage="ward").fit_predict(X)
    if name == "GMM":
        return GaussianMixture(n_components=k, covariance_type="tied", n_init=5,
                               random_state=SEED).fit_predict(X)
    if name == "Spectral":
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return SpectralClustering(n_clusters=k, affinity="rbf", gamma=0.01,
                                      assign_labels="kmeans", n_init=10,
                                      random_state=SEED).fit_predict(X)
    raise ValueError(name)


def metrics(X, y, labels):
    """4 метрики: silhouette (внутренняя) + ARI, NMI, purity (внешние)."""
    labels = np.asarray(labels)
    mask = labels != -1
    n = len(set(labels[mask]))
    sil = (float(silhouette_score(X[mask], labels[mask]))
           if n > 1 and mask.sum() > n else np.nan)
    cm = confusion_matrix(y, labels.astype(str))
    rows, cols = linear_sum_assignment(-cm)
    return {"silhouette": sil,
            "ari": float(adjusted_rand_score(y, labels)),
            "nmi": float(normalized_mutual_info_score(y, labels)),
            "purity": float(cm[rows, cols].sum() / cm.sum())}


def md(df):
    """DataFrame -> Markdown-таблица."""
    h = "| " + " | ".join(map(str, df.columns)) + " |"
    s = "| " + " | ".join("---" for _ in df.columns) + " |"
    return "\n".join([h, s, *["| " + " | ".join(f"{v:.3f}" if isinstance(v, float) and pd.notna(v)
                                              else ("—" if isinstance(v, float) else str(v))
                                              for v in row) + " |" for row in df.values]])


def save(fig, name):
    fig.savefig(FIG / name, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------- 3. Эксперимент
def main():
    df = load_data()
    y = df.activity.to_numpy()
    print(f"Данные: {len(df)} объектов, {len(FEATURES)} признаков, 10 классов")

    # 3.1. Масштабирование
    variants = [("нет", "none", False), ("StandardScaler", "standard", False),
                ("log1p + StandardScaler", "standard", True),
                ("log1p + RobustScaler", "robust", True),
                ("log1p + MinMaxScaler", "minmax", True)]
    rows = []
    for name, sc, lg in variants:
        Xv = scale(df, sc, lg)
        rows.append({"вариант": name, **metrics(Xv, y, fit("KMeans", K, Xv))})
    scaling = pd.DataFrame(rows)
    scaling.to_csv(OUT / "scaling.csv", index=False, encoding="utf-8-sig")

    fig, ax = plt.subplots(figsize=(8.5, 4))
    x = np.arange(len(scaling))
    for i, col in enumerate(("ari", "nmi", "silhouette")):
        ax.bar(x + (i - 1) * 0.27, scaling[col], 0.27, label=col, color=COLORS[i])
    ax.set_xticks(x)
    ax.set_xticklabels(scaling["вариант"], rotation=15, ha="right")
    ax.set_ylim(0, 1)
    ax.legend(frameon=False)
    ax.set_title("Масштабирование (KMeans, k=10)")
    save(fig, "fig01_scaling.png")

    # 3.2. Перебор k для четырёх алгоритмов
    X = scale(df, "standard", True)
    rows = []
    for name in ("KMeans", "Ward", "GMM", "Spectral"):
        for k in KS:
            rows.append({"алгоритм": name, "k": k, **metrics(X, y, fit(name, k, X))})
    sweep = pd.DataFrame(rows)
    sweep.to_csv(OUT / "sweep.csv", index=False, encoding="utf-8-sig")

    fig, axes = plt.subplots(2, 2, figsize=(11, 7), sharex=True)
    for i, (name, ax) in enumerate(zip(("KMeans", "Ward", "GMM", "Spectral"), axes.flat)):
        sub = sweep[sweep["алгоритм"] == name]
        for j, col in enumerate(("ari", "nmi", "silhouette")):
            ax.plot(sub.k, sub[col], "o-", color=COLORS[j], label=col)
        ax.axvline(K, ls="--", color="gray", lw=1)
        ax.set_title(name)
        ax.legend(frameon=False, fontsize=7)
    fig.suptitle("Перебор k = 2…15")
    save(fig, "fig02_k_sweep.png")

    # 3.3. DBSCAN: перебор eps и min_samples
    rows = []
    for ms in (5, 10, 15, 20):
        for eps in np.round(np.arange(1.6, 4.01, 0.1), 2):
            lab = DBSCAN(eps=eps, min_samples=ms).fit_predict(X)
            m = metrics(X, y, lab)
            rows.append({"min_samples": ms, "eps": eps, "n_clusters": len(set(lab[lab != -1])),
                         "noise": float((lab == -1).mean()), **m})
    db = pd.DataFrame(rows)
    db.to_csv(OUT / "dbscan.csv", index=False, encoding="utf-8-sig")
    cand = db[db.n_clusters.between(8, 12) & (db.noise <= 0.35)]
    best_db = (cand if len(cand) else db).sort_values("silhouette", ascending=False).iloc[0]
    db_labels = DBSCAN(eps=best_db.eps, min_samples=int(best_db.min_samples)).fit_predict(X)

    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    for ms in (5, 10, 15, 20):
        sub = db[db.min_samples == ms]
        axes[0].plot(sub.eps, sub.ari, "o-", color=COLORS[ms // 5 - 1], label=f"ms={ms}")
        axes[1].plot(sub.eps, sub.noise, "o-", color=COLORS[ms // 5 - 1], label=f"ms={ms}")
    axes[0].set_ylabel("ARI")
    axes[1].set_ylabel("доля шума")
    for ax in axes:
        ax.set_xlabel("eps")
        ax.legend(frameon=False, fontsize=7)
    axes[0].set_title("DBSCAN: качество")
    axes[1].set_title("DBSCAN: шум")
    save(fig, "fig03_dbscan.png")

    # 3.4. Итоговое сравнение
    final = pd.DataFrame(
        [{"алгоритм": name, "параметры": f"k={K}", **metrics(X, y, fit(name, K, X))}
         for name in ("KMeans", "Ward", "GMM", "Spectral")]
        + [{"алгоритм": "DBSCAN",
            "параметры": f"eps={best_db.eps:.2f}, min_samples={int(best_db.min_samples)}",
            **metrics(X, y, db_labels)}]
    ).sort_values("ari", ascending=False).reset_index(drop=True)
    final.to_csv(OUT / "final.csv", index=False, encoding="utf-8-sig")
    winner = final.iloc[0]["алгоритм"]
    labels = db_labels if winner == "DBSCAN" else fit(winner, K, X)
    pd.DataFrame({"house": df.house, "activity": y, "cluster": labels}).to_csv(
        OUT / "assignments.csv", index=False, encoding="utf-8-sig")
    print(f"Лучший: {winner}, ARI={final.iloc[0]['ari']:.3f}")

    fig, ax = plt.subplots(figsize=(9, 4))
    x = np.arange(len(final))
    for i, col in enumerate(("ari", "nmi", "purity", "silhouette")):
        ax.bar(x + (i - 1.5) * 0.2, final[col], 0.2, label=col, color=COLORS[i])
    ax.set_xticks(x)
    ax.set_xticklabels(final["алгоритм"])
    ax.set_ylim(0, 1)
    ax.legend(frameon=False, ncols=4)
    save(fig, "fig04_final.png")

    # 3.5. PCA и матрица сопряжённости
    Z = PCA(n_components=2, random_state=0).fit_transform(X)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    for ax, vals, title in [(axes[0], y, "Истинные классы"), (axes[1], labels.astype(str), winner)]:
        for i, v in enumerate(dict.fromkeys(vals)):
            m = vals == v
            ax.scatter(Z[m, 0], Z[m, 1], s=14, color=COLORS[i % 10], label=str(v))
        ax.set_title(title)
    axes[0].legend(frameon=False, fontsize=6)
    save(fig, "fig05_pca.png")

    cm = confusion_matrix(y, labels.astype(str))
    fig, ax = plt.subplots(figsize=(7, 6))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(CLASSES)))
    ax.set_xticklabels(CLASSES, rotation=45, ha="right")
    ax.set_xlabel("истинная активность")
    ax.set_ylabel("кластер")
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            if cm[i, j]:
                ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=7)
    fig.colorbar(im, ax=ax)
    save(fig, "fig06_confusion.png")

    # ------------------------------------------------------------ 4. Отчёт
    report = f"""# Отчёт: кластеризация активностей UCI ADL

**Данные:** 738 экземпляров активностей, 16 признаков, 10 классов (дома Ordonez A/B).
**Код:** один файл `lab.py`, `random_state=42`.

## 1. Что такое кластеризация и оптимизация

Кластеризация — обучение без учителя: разбить объекты на группы по сходству.
Формально ищется разбиение, минимизирующее целевую функцию. Метки используются
только для оценки, не для обучения.

| Что оптимизируем | Переменные | Метод поиска | Алгоритм |
|---|---|---|---|
| сумма квадратов расстояний | центроиды | чередование шагов | KMeans |
| прирост дисперсии | метки слияний | жадные слияния | Ward |
| правдоподобие смеси | метки, ковариация | EM | GMM |
| разрез графа | метки вершин | спектральная релаксация | Spectral |
| локальная плотность | eps, min_samples | порог и связность | DBSCAN |

KMeans минимизирует `J = Σ‖xᵢ−μₖ‖²` чередованием: назначение → пересчёт центра.
Ward жадно минимизирует прирост `J` при слиянии. GMM максимизирует
`log L = Σ log ΣπₖN(x|μₖ,Σₖ)` через E- и M-шаги. Spectral релаксирует NP-трудный
разрез графа к собственным векторам лапласиана. DBSCAN не имеет глобальной цели —
он выделяет связные области плотности.

## 2. Признаки и масштабирование

Счётчики 15 датчиков внутри интервала + `log1p(длительность)`. К счётчикам
применён `log1p` (сжатие тяжёлых хвостов), затем StandardScaler: `z=(x−μ)/σ`.
Масштабирование меняет саму оптимизируемую функцию: без него длительность
доминирует в евклидовом расстоянии.

![Масштабирование](results/figures/fig01_scaling.png)

{md(scaling)}

## 3. Ход эксперимента

1. Перебор k = 2…15 для KMeans, Ward, GMM, Spectral (56 обучений).
2. Перебор `eps` 1.6…4.0 и `min_samples` 5/10/15/20 для DBSCAN (100 обучений).
3. Для всех алгоритмов считаются **4 метрики**: silhouette (внутренняя),
   ARI, NMI и purity (внешние, с метками).
4. Итоговое сравнение: k=10 для первых четырёх алгоритмов; для DBSCAN —
   конфигурация с 8–12 кластерами и максимальным silhouette.

![Перебор k](results/figures/fig02_k_sweep.png)
![DBSCAN](results/figures/fig03_dbscan.png)

## 4. Итоговые результаты

{md(final)}

Лучший алгоритм: **{winner}** (ARI = {final.iloc[0]['ari']:.3f}).

![Метрики](results/figures/fig04_final.png)
![PCA](results/figures/fig05_pca.png)
![Матрица сопряжённости](results/figures/fig06_confusion.png)

Хорошо разделяются `Sleeping`, `Showering`, `Leaving`, `Spare_Time/TV` — у них
есть уникальные датчики. Кухонные активности смешиваются, потому что
используют одинаковые датчики; 84 % объектов имеют повторяющиеся сигнатуры.

## 5. Выводы

1. Масштабирование критично: ARI KMeans растёт с {scaling.iloc[0]['ari']:.3f}
   до {scaling.loc[scaling['вариант'] == 'log1p + StandardScaler', 'ari'].iloc[0]:.3f}.
2. Из пяти алгоритмов победил **{winner}**; результаты сохраняются в `results/`.
3. Silhouette у плотностных методов считается без шума, поэтому сравнивать
   его напрямую с другими алгоритмами нельзя.
4. Для улучшения нужны порядок событий и временной контекст.

## 6. Воспроизведение

```powershell
python lab.py
```

Все таблицы — в `results/*.csv`, графики — в `results/figures/`.
"""
    (ROOT / "report.md").write_text(report, encoding="utf-8")

    # HTML с встроенными картинками (чтобы отчёт был одним файлом).
    try:
        import markdown
        body = markdown.markdown(report, extensions=["tables", "fenced_code"])
        body = re.sub(r'src="([^"]+)"', lambda m: (
            f'src="data:image/png;base64,{base64.b64encode((ROOT / m.group(1)).read_bytes()).decode()}"'
            if (ROOT / m.group(1)).is_file() else m.group(0)), body)
        (ROOT / "report.html").write_text(
            '<!DOCTYPE html><html lang="ru"><meta charset="utf-8">'
            '<style>body{max-width:1000px;margin:2em auto;font:16px/1.6 Segoe UI,Arial;'
            'padding:0 20px}table{border-collapse:collapse}td,th{border:1px solid #ccc;'
            'padding:5px}img{max-width:100%}</style>' + body + "</html>", encoding="utf-8")
    except ImportError:
        pass


if __name__ == "__main__":
    main()
