"""
Эксперименты по подбору гиперпараметров Perceptron и MLPClassifier
и итоговая проверка на тестовой выборке.

Принцип: все гиперпараметры выбираются ТОЛЬКО по validation-выборке;
test используется один раз, в самом конце.

Запуск:  python experiments.py [путь/к/letter-recognition.data]
Результаты: results.json и графики в папке figures/
"""
import json
import os
import sys
import time
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.linear_model import Perceptron
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler

from split_dataset import load_data, split_data

warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
DATA = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "letter-recognition.data")
FIG = os.path.join(HERE, "figures")
os.makedirs(FIG, exist_ok=True)

ARCH = (64, 64)
MAX_ITER = 200
SEEDS = [0, 1]            # разные инициализации весов -> среднее и разброс
plt.rcParams.update({"figure.dpi": 130, "axes.grid": True, "grid.alpha": .3})

# ------------------------------------------------------------ данные
X, y = load_data(DATA)
X_tr, X_va, X_te, y_tr, y_va, y_te = split_data(X, y, seed=42)
sc = StandardScaler().fit(X_tr)
Xtr, Xva, Xte = sc.transform(X_tr), sc.transform(X_va), sc.transform(X_te)
R = {}                    # все результаты


def run_mlp(seed, **kw):
    params = dict(hidden_layer_sizes=ARCH, max_iter=MAX_ITER, random_state=seed)
    params.update(kw)
    t = time.time()
    m = MLPClassifier(**params).fit(Xtr, y_tr)
    return dict(train=accuracy_score(y_tr, m.predict(Xtr)),
                val=accuracy_score(y_va, m.predict(Xva)),
                time=time.time() - t, n_iter=int(m.n_iter_),
                converged=bool(m.n_iter_ < MAX_ITER)), m


def avg(runs):
    out = {}
    for k in ("train", "val", "time", "n_iter"):
        v = [r[k] for r in runs]
        out[k] = float(np.mean(v)); out[k + "_std"] = float(np.std(v))
    out["converged"] = float(np.mean([r["converged"] for r in runs]))
    return out


def mlp_avg(seeds, **kw):
    return avg([run_mlp(s, **kw)[0] for s in seeds])


def save():
    json.dump(R, open(os.path.join(HERE, "results.json"), "w"), indent=1)


# ============== A. Сравнение алгоритмов оптимизации (параметры по умолчанию)
print("A. solver", flush=True)
R["A_solver"] = {s: mlp_avg(SEEDS, solver=s) for s in ["sgd", "adam", "lbfgs"]}
save()

# ============== B. Коэффициент обучения (learning_rate_init), alpha=1e-4
print("B. learning rate", flush=True)
LRS = [1e-4, 3e-4, 1e-3, 1e-2, 3e-2, 1e-1]
R["B_lr"] = {s: {str(lr): mlp_avg(SEEDS, solver=s, learning_rate_init=lr) for lr in LRS}
             for s in ["sgd", "adam"]}
best_lr = {s: max(LRS, key=lambda lr: R["B_lr"][s][str(lr)]["val"]) for s in ["sgd", "adam"]}
R["B_best_lr"] = best_lr
save()

# ============== C. Параметр регуляризации alpha (L2), лучший lr для каждого solver
print("C. alpha", flush=True)
ALPHAS = [0.0, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1.0]
R["C_alpha"] = {}
for s in ["adam", "sgd", "lbfgs"]:
    seeds = SEEDS if s == "adam" else SEEDS[:1]
    kw = {} if s == "lbfgs" else {"learning_rate_init": best_lr[s]}
    R["C_alpha"][s] = {str(a): mlp_avg(seeds, solver=s, alpha=a, **kw) for a in ALPHAS}
save()

# ============== D. Совместная сетка lr x alpha (adam) - тепловая карта
print("D. grid", flush=True)
G_LR = [1e-3, 3e-3, 1e-2]
G_AL = [1e-4, 1e-3, 1e-2]
R["D_grid"] = {"lr": G_LR, "alpha": G_AL,
               "val": [[mlp_avg(SEEDS[:1], solver="adam", learning_rate_init=lr, alpha=a)["val"]
                        for a in G_AL] for lr in G_LR]}
save()

# ============== E. Perceptron: eta0, penalty, alpha
print("E. perceptron", flush=True)


def run_perc(seed, **kw):
    p = dict(max_iter=1000, tol=1e-3, random_state=seed)
    p.update(kw)
    m = Perceptron(**p).fit(Xtr, y_tr)
    return dict(train=accuracy_score(y_tr, m.predict(Xtr)),
                val=accuracy_score(y_va, m.predict(Xva)), time=0.0, n_iter=0,
                converged=True), m


ETAS = [0.001, 0.01, 0.1, 1.0, 10.0]
PENS = [None, "l2", "l1", "elasticnet"]
PALPHAS = [1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1]
R["E_eta0"] = {str(e): avg([run_perc(s, eta0=e)[0] for s in [0, 1, 2]]) for e in ETAS}
R["E_eta0_l2"] = {str(e): avg([run_perc(s, eta0=e, penalty="l2", alpha=1e-3)[0] for s in [0, 1, 2]])
                  for e in ETAS}
R["E_penalty_alpha"] = {str(p): {str(a): avg([run_perc(s, penalty=p, alpha=a)[0] for s in [0, 1, 2]])
                                 for a in PALPHAS} for p in PENS}
save()

# ====================================================================
# Выбор лучших параметров по validation
# ====================================================================
cands = []
for s in R["C_alpha"]:
    for a, r in R["C_alpha"][s].items():
        cands.append((r["val"], s, float(a), None if s == "lbfgs" else best_lr[s]))
for i, lr in enumerate(G_LR):
    for j, a in enumerate(G_AL):
        cands.append((R["D_grid"]["val"][i][j], "adam", a, lr))
cands.sort(reverse=True)
_, b_solver, b_alpha, b_lr = cands[0]
best = dict(solver=b_solver, alpha=b_alpha)
if b_lr is not None:
    best["learning_rate_init"] = b_lr
R["best_mlp"] = best
print("Лучшие параметры MLP:", best, flush=True)

pb = max(((v["val"], p, a) for p, d in R["E_penalty_alpha"].items() for a, v in d.items()))
best_perc = dict(penalty=None if pb[1] == "None" else pb[1], alpha=float(pb[2]))
R["best_perceptron"] = best_perc

# ====================================================================
# Итоговая проверка на ТЕСТОВОЙ выборке
# ====================================================================
print("F. test", flush=True)
FINAL_SEEDS = [0, 1, 2, 3, 4]
final = {"MLP (по умолчанию)": [], "MLP (лучшие параметры)": [], "Perceptron (по умолчанию)": [],
         "Perceptron (лучшие параметры)": []}
models = {}
for s in FINAL_SEEDS:
    for name, mk in [
        ("MLP (по умолчанию)", lambda s: MLPClassifier(hidden_layer_sizes=ARCH, max_iter=MAX_ITER, random_state=s)),
        ("MLP (лучшие параметры)", lambda s: MLPClassifier(hidden_layer_sizes=ARCH, max_iter=MAX_ITER, random_state=s, **best)),
        ("Perceptron (по умолчанию)", lambda s: Perceptron(max_iter=1000, tol=1e-3, random_state=s)),
        ("Perceptron (лучшие параметры)", lambda s: Perceptron(max_iter=1000, tol=1e-3, random_state=s, **best_perc)),
    ]:
        m = mk(s).fit(Xtr, y_tr)
        final[name].append(dict(train=accuracy_score(y_tr, m.predict(Xtr)),
                                val=accuracy_score(y_va, m.predict(Xva)),
                                test=accuracy_score(y_te, m.predict(Xte))))
        models[(name, s)] = m
R["F_test"] = {k: {m: [r[m] for r in v] for m in ("train", "val", "test")} for k, v in final.items()}
best_m = models[("MLP (лучшие параметры)", 0)]
pred = best_m.predict(Xte)
cm = confusion_matrix(y_te, pred, labels=sorted(set(y)))
R["F_per_class_acc"] = {c: float(cm[i, i] / cm[i].sum()) for i, c in enumerate(sorted(set(y)))}
save()

# ====================================================================
# Графики
# ====================================================================
def band(ax, xs, rs, key, label, **kw):
    m = np.array([r[key] for r in rs]); sd = np.array([r[key + "_std"] for r in rs]) if key + "_std" in rs[0] else 0
    ax.plot(xs, m, marker="o", label=label, **kw)
    if np.any(sd):
        ax.fill_between(xs, m - sd, m + sd, alpha=.15)


# 1. solver
fig, ax = plt.subplots(1, 2, figsize=(9, 3.6))
names = list(R["A_solver"])
w = .38; xs = np.arange(len(names))
ax[0].bar(xs - w / 2, [R["A_solver"][n]["train"] for n in names], w, label="train")
ax[0].bar(xs + w / 2, [R["A_solver"][n]["val"] for n in names], w, yerr=[R["A_solver"][n]["val_std"] for n in names], label="validation")
ax[0].set_xticks(xs, names); ax[0].set_ylim(.8, 1.005); ax[0].set_ylabel("accuracy"); ax[0].legend(); ax[0].set_title("Точность")
ax[1].bar(names, [R["A_solver"][n]["time"] for n in names], color="tab:gray")
ax[1].set_ylabel("время обучения, с"); ax[1].set_title("Время обучения")
fig.tight_layout(); fig.savefig(f"{FIG}/1_solver.png"); plt.close(fig)

# 2. learning rate
fig, ax = plt.subplots(1, 2, figsize=(9, 3.6))
for s, c in [("sgd", "tab:orange"), ("adam", "tab:blue")]:
    rs = [R["B_lr"][s][str(lr)] for lr in LRS]
    band(ax[0], LRS, rs, "val", f"{s} (val)", color=c)
    ax[0].plot(LRS, [r["train"] for r in rs], ls="--", color=c, alpha=.6, label=f"{s} (train)")
    ax[1].plot(LRS, [r["n_iter"] for r in rs], marker="o", color=c, label=s)
ax[0].set_xscale("log"); ax[0].set_xlabel("learning_rate_init"); ax[0].set_ylabel("accuracy"); ax[0].legend(fontsize=7)
ax[0].set_title("Точность от коэффициента обучения")
ax[1].set_xscale("log"); ax[1].axhline(MAX_ITER, color="r", ls=":", label="max_iter")
ax[1].set_xlabel("learning_rate_init"); ax[1].set_ylabel("число эпох"); ax[1].legend(); ax[1].set_title("Скорость сходимости")
fig.tight_layout(); fig.savefig(f"{FIG}/2_learning_rate.png"); plt.close(fig)

# 3. alpha
fig, ax = plt.subplots(figsize=(5.5, 3.8))
xs = [a if a > 0 else 1e-6 for a in ALPHAS]
for s, c in [("adam", "tab:blue"), ("sgd", "tab:orange"), ("lbfgs", "tab:green")]:
    rs = [R["C_alpha"][s][str(a)] for a in ALPHAS]
    ax.plot(xs, [r["val"] for r in rs], marker="o", color=c, label=f"{s} (val)")
    ax.plot(xs, [r["train"] for r in rs], ls="--", color=c, alpha=.5, label=f"{s} (train)")
ax.set_xscale("log"); ax.set_xlabel("alpha (L2), 0 показан как 1e-6"); ax.set_ylabel("accuracy")
ax.legend(fontsize=7); ax.set_title("Влияние параметра регуляризации")
fig.tight_layout(); fig.savefig(f"{FIG}/3_alpha.png"); plt.close(fig)

# 4. heatmap
fig, ax = plt.subplots(figsize=(4.8, 3.6))
Z = np.array(R["D_grid"]["val"])
im = ax.imshow(Z, cmap="viridis", origin="lower")
ax.set_xticks(range(len(G_AL)), [f"{a:g}" for a in G_AL]); ax.set_yticks(range(len(G_LR)), [f"{l:g}" for l in G_LR])
ax.set_xlabel("alpha"); ax.set_ylabel("learning_rate_init"); ax.grid(False)
for i in range(Z.shape[0]):
    for j in range(Z.shape[1]):
        ax.text(j, i, f"{Z[i, j]:.4f}", ha="center", va="center", color="w", fontsize=8)
ax.set_title("MLP, adam: val accuracy"); fig.colorbar(im)
fig.tight_layout(); fig.savefig(f"{FIG}/4_grid_heatmap.png"); plt.close(fig)

# 5. perceptron
fig, ax = plt.subplots(1, 2, figsize=(9, 3.6))
ax[0].plot(ETAS, [R["E_eta0"][str(e)]["val"] for e in ETAS], marker="o", label="penalty=None")
ax[0].plot(ETAS, [R["E_eta0_l2"][str(e)]["val"] for e in ETAS], marker="s", label="penalty=l2, alpha=1e-3")
ax[0].set_xscale("log"); ax[0].set_xlabel("eta0"); ax[0].set_ylabel("val accuracy"); ax[0].legend(fontsize=7)
ax[0].set_title("Perceptron: коэффициент обучения")
for p in PENS:
    ax[1].plot(PALPHAS, [R["E_penalty_alpha"][str(p)][str(a)]["val"] for a in PALPHAS], marker="o", label=str(p))
ax[1].set_xscale("log"); ax[1].set_xlabel("alpha"); ax[1].set_ylabel("val accuracy"); ax[1].legend(fontsize=7)
ax[1].set_title("Perceptron: регуляризация")
fig.tight_layout(); fig.savefig(f"{FIG}/5_perceptron.png"); plt.close(fig)

# 6. итог на test
fig, ax = plt.subplots(figsize=(6.5, 3.6))
keys = list(R["F_test"]); w = .27; xs = np.arange(len(keys))
for i, (m, lab) in enumerate([("train", "train"), ("val", "validation"), ("test", "test")]):
    ax.bar(xs + (i - 1) * w, [np.mean(R["F_test"][k][m]) for k in keys], w,
           yerr=[np.std(R["F_test"][k][m]) for k in keys], label=lab)
ax.set_xticks(xs, [k.replace(" (", "\n(") for k in keys], fontsize=7); ax.set_ylim(.4, 1.02)
ax.set_ylabel("accuracy"); ax.legend(); ax.set_title("Итоговая точность моделей")
fig.tight_layout(); fig.savefig(f"{FIG}/6_final.png"); plt.close(fig)

# 7. confusion matrix
fig, ax = plt.subplots(figsize=(6, 5.2))
labs = sorted(set(y))
ax.imshow(cm, cmap="Blues"); ax.grid(False)
ax.set_xticks(range(26), labs, fontsize=6); ax.set_yticks(range(26), labs, fontsize=6)
ax.set_xlabel("предсказано"); ax.set_ylabel("истинная буква"); ax.set_title("Матрица ошибок, MLP, test")
fig.tight_layout(); fig.savefig(f"{FIG}/7_confusion.png"); plt.close(fig)
print("ГОТОВО", flush=True)