"""Data statistics + training-process figures -> docs/figs/data, docs/figs/training."""
import json, csv, os, re, collections
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

R = "C:/HanLi-Retriever"
DOUT, TOUT = f"{R}/docs/figs/data", f"{R}/docs/figs/training"
os.makedirs(DOUT, exist_ok=True); os.makedirs(TOUT, exist_ok=True)

BLUE, ORANGE, AQUA, YELLOW = "#257de0", "#f47230", "#00b894", "#f2a600"
TXT, TXT2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 10, "text.color": TXT,
    "axes.labelcolor": TXT2, "axes.edgecolor": "#bbbbbb", "xtick.color": TXT2, "ytick.color": TXT2,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "axes.grid.axis": "y",
    "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True, "legend.frameon": False,
    "savefig.dpi": 200, "savefig.bbox": "tight", "axes.titlesize": 11, "axes.titleweight": "bold",
})

def save(fig, path):
    fig.savefig(path + ".png"); fig.savefig(path + ".pdf"); plt.close(fig); print("wrote", path)

# ---------------- data ----------------
ann = json.load(open(f"{R}/datasets/annotations.json"))
have = {f[:-4] for f in os.listdir(f"{R}/datasets/k400_feats")}
have_omni = {f[:-4] for f in os.listdir(f"{R}/datasets/omni_av_feats")}
split = {s: {k: v for k, v in ann.items() if v["subset"] == s and k in have} for s in ("train", "val_seen")}
tax = list(csv.DictReader(open(f"{R}/datasets/taxonomy.csv", encoding="utf-8")))
steps_per_recipe = collections.Counter((r["activity"], r["variation"]) for r in tax)

stats = {}
for s, d in split.items():
    segs = [a for v in d.values() for a in v["annotations"]]
    dur = np.array([v["duration"] for v in d.values()])
    sl = np.array([a["segment"][1] - a["segment"][0] for a in segs])
    stats[s] = dict(
        videos=len(d), segments=len(segs), recipes=len({(v["activity"], v["variation"]) for v in d.values()}),
        hours=dur.sum() / 3600, dur_median=np.median(dur), seg_median=np.median(sl),
        seg_per_video=len(segs) / len(d),
        full_match=sum(a["partial"] == "Full Match" for a in segs) / len(segs),
        coverage=np.median([sum(a["segment"][1] - a["segment"][0] for a in v["annotations"]) / v["duration"] for v in d.values()]),
    )
assert len(steps_per_recipe) == 617, len(steps_per_recipe)
assert stats["train"]["videos"] == 7149 and stats["val_seen"]["videos"] == 510, {s: stats[s]["videos"] for s in stats}
for s in stats: print(s, {k: round(float(v), 3) for k, v in stats[s].items()})
print("taxonomy steps", len(tax), "recipes", len(steps_per_recipe))
json.dump({s: {k: float(v) for k, v in st.items()} for s, st in stats.items()}, open(f"{DOUT}/stats.json", "w"), indent=1)

LBL = {"train": "train", "val_seen": "val_seen"}
COL = {"train": BLUE, "val_seen": ORANGE}

# d1: data availability funnel
fig, ax = plt.subplots(figsize=(7.2, 2.8))
rows = [("train: có nhãn", 17472), ("train: có feature K400+BEATs", 7149), ("train: có thêm teacher OmniRetriever", 6754),
        ("val_seen: có nhãn", 600), ("val_seen: có feature", 510), ("val_seen: có teacher", 510)]
y = np.arange(len(rows))[::-1]
cols = [BLUE] * 3 + [ORANGE] * 3
ax.barh(y, [r[1] for r in rows], color=cols, height=0.62)
for yi, (name, n) in zip(y, rows):
    ax.text(n + 200, yi, f"{n:,}".replace(",", "."), va="center", fontsize=9, color=TXT)
ax.set_yticks(y, [r[0] for r in rows]); ax.set_xlabel("số video")
ax.grid(axis="x"); ax.grid(axis="y", visible=False); ax.set_xlim(0, 19500)
ax.set_title("Số video theo mức độ sẵn có dữ liệu", loc="left")
save(fig, f"{DOUT}/d1_availability")

# d2: video duration
fig, ax = plt.subplots(figsize=(6.4, 3.2))
bins = np.arange(0, 1260, 40)
for s in ("train", "val_seen"):
    dur = [v["duration"] for v in split[s].values()]
    print(s, "videos > 1240 s:", sum(d > 1240 for d in dur), "max", max(dur))
    ax.hist(np.clip(dur, 0, 1239), bins=bins, weights=np.full(len(dur), 1 / len(dur)), histtype="step", lw=2, color=COL[s],
            label=f"{LBL[s]} (n={len(dur)}, trung vị {np.median(dur):.0f} s)")
ax.set_xlabel("độ dài video (giây; cột cuối gộp ≥ 1.200 s)"); ax.set_ylabel("tỉ lệ video"); ax.legend()
ax.set_title("Phân bố độ dài video", loc="left")
save(fig, f"{DOUT}/d2_video_duration")

# d3: step segment duration (log) + relative length
fig, axs = plt.subplots(1, 2, figsize=(10, 3.2))
for s in ("train", "val_seen"):
    segs = [(a["segment"][1] - a["segment"][0], v["duration"]) for v in split[s].values() for a in v["annotations"]]
    sl = np.array([x for x, _ in segs]); rel = np.array([x / d for x, d in segs])
    axs[0].hist(sl, bins=np.logspace(-0.5, 3, 36), weights=np.full(len(sl), 1 / len(sl)), histtype="step", lw=2, color=COL[s],
                label=f"{LBL[s]} (n={len(sl)}, trung vị {np.median(sl):.1f} s)")
    axs[1].hist(rel, bins=np.linspace(0, 1, 41), weights=np.full(len(rel), 1 / len(rel)), histtype="step", lw=2, color=COL[s],
                label=f"{LBL[s]} (trung vị {np.median(rel):.3f})")
axs[0].set_xscale("log"); axs[0].set_xlabel("độ dài đoạn bước (giây, thang log)"); axs[0].set_ylabel("tỉ lệ đoạn")
axs[1].set_xlabel("độ dài đoạn / độ dài video"); axs[1].set_yscale("log"); axs[1].set_ylabel("tỉ lệ đoạn (thang log)")
axs[0].legend(fontsize=8, loc="upper right", bbox_to_anchor=(1.04, 1.0)); axs[0].set_ylim(0, 0.105); axs[1].legend(fontsize=8.5)
axs[0].set_title("Độ dài đoạn bước", loc="left"); axs[1].set_title("Tỉ lệ đoạn so với video", loc="left")
save(fig, f"{DOUT}/d3_step_duration")

# d4: segments per video & steps per recipe
fig, axs = plt.subplots(1, 2, figsize=(10, 3.2))
for s in ("train", "val_seen"):
    n = [len(v["annotations"]) for v in split[s].values()]
    c = collections.Counter(n); xs = np.arange(1, max(n) + 1)
    w = 0.4; off = -w / 2 if s == "train" else w / 2
    axs[0].bar(xs + off, [c[x] / len(n) for x in xs], width=w, color=COL[s], label=f"{LBL[s]} (TB {np.mean(n):.1f})")
axs[0].set_xlabel("số đoạn GT trong một video"); axs[0].set_ylabel("tỉ lệ video"); axs[0].legend()
axs[0].set_title("Số đoạn bước mỗi video", loc="left"); axs[0].set_xlim(0, 30)
c = collections.Counter(steps_per_recipe.values()); xs = np.arange(min(c), max(c) + 1)
axs[1].bar(xs, [c[x] for x in xs], color=AQUA, width=0.8)
axs[1].set_xlabel("số bước trong recipe (taxonomy)"); axs[1].set_ylabel("số recipe")
axs[1].set_title(f"Số bước mỗi recipe ({len(steps_per_recipe)} recipe, {len(tax)} bước)", loc="left")
save(fig, f"{DOUT}/d4_steps_count")

# d5: long tail of videos per recipe (train)
cnt = collections.Counter(v["activity"] + ("" if v["variation"] == "none" else f" ({v['variation']})") for v in split["train"].values())
vals = np.array(sorted(cnt.values(), reverse=True))
fig, ax = plt.subplots(figsize=(8, 3.2))
ax.bar(np.arange(len(vals)), vals, width=1.0, color=BLUE)
ax.set_xlabel(f"recipe (sắp xếp giảm dần; {len(vals)} recipe có video train)"); ax.set_ylabel("số video train")
top = cnt.most_common(3)
ax.text(0.98, 0.92, "nhiều nhất: " + "; ".join(f"{a} ({n})" for a, n in top), transform=ax.transAxes,
        ha="right", fontsize=8.5, color=TXT)
ax.text(0.98, 0.80, f"trung vị {np.median(vals):.0f} video/recipe, ít nhất {vals.min()}", transform=ax.transAxes,
        ha="right", fontsize=8.5, color=TXT)
ax.set_xlim(-2, len(vals) + 2)
ax.set_title("Đuôi dài: số video train mỗi recipe", loc="left")
save(fig, f"{DOUT}/d5_recipe_longtail")

# d6: where steps occur in a video + match type
fig, axs = plt.subplots(1, 2, figsize=(10, 3.2), gridspec_kw={"width_ratios": [2, 1]})
for s in ("train", "val_seen"):
    cen = [(a["segment"][0] + a["segment"][1]) / 2 / v["duration"] for v in split[s].values() for a in v["annotations"]]
    axs[0].hist(cen, bins=np.linspace(0, 1, 26), density=True, histtype="step", lw=2, color=COL[s], label=LBL[s])
axs[0].set_xlabel("tâm đoạn / độ dài video"); axs[0].set_ylabel("mật độ"); axs[0].legend()
axs[0].set_title("Vị trí các bước trong video", loc="left")
xs = np.arange(2)
for i, s in enumerate(("train", "val_seen")):
    f = stats[s]["full_match"]
    axs[1].bar(i, f, color=AQUA, width=0.55); axs[1].bar(i, 1 - f, bottom=f, color=YELLOW, width=0.55)
    axs[1].text(i, f / 2, f"Full\n{f:.0%}", ha="center", va="center", fontsize=8.5)
    axs[1].text(i, f + (1 - f) / 2, f"Partial\n{1 - f:.0%}", ha="center", va="center", fontsize=8.5)
axs[1].set_xticks(xs, ["train", "val_seen"]); axs[1].set_ylim(0, 1); axs[1].set_ylabel("tỉ lệ đoạn")
axs[1].set_title("Loại khớp với văn bản bước", loc="left")
save(fig, f"{DOUT}/d6_position_match")

# ---------------- training ----------------
def from_json(name):
    d = json.load(open(f"{R}/experiments/runs/{name}.json"))
    h = d["history"]
    return {"epoch": [e["epoch"] for e in h], "loss": [e["final_loss"] for e in h],
            **{k: [e[k] for e in h] for k in ("mAP", "OmniCosC", "OmniR@1", "ArtAcc")}}, h

LINE = re.compile(r"epoch\s+(\d+)/\d+.*?loss ([\d.]+) \|.*?mAP ([\d.]+)\s+ArtAcc ([\d.]+)\s+OmniCosC ([\d.]+)\s+OmniR@1 ([\d.]+)")
def from_log(run):
    rows = [LINE.search(l) for l in open(f"{R}/ckpt/{run}/train.log", encoding="utf-8", errors="ignore")]
    rows = [m.groups() for m in rows if m]
    out = {"epoch": [int(r[0]) for r in rows]}
    for i, k in enumerate(("loss", "mAP", "ArtAcc", "OmniCosC", "OmniR@1"), 1):
        out[k] = [float(r[i]) for r in rows]
    return out

run1, _ = from_json("DESKTOP-8PSQBN9-20261114-233215")
run4, run4_hist = from_json("DESKTOP-8PSQBN9-20261115-094337")
runs = [("run1: mốc (5.826 video)", run1, BLUE), ("run4: + InfoNCE, span head 6 tầng", run4, ORANGE),
        ("run17: iou_target='all' (7.149 video)", from_log("run17"), AQUA),
        ("run19: run17 + step scoring", from_log("run19"), YELLOW)]
for n, r, _ in runs: print(n, len(r["epoch"]), "epochs, best mAP", max(r["mAP"]))

fig, axs = plt.subplots(2, 3, figsize=(13, 6.4))
panels = [("loss", "loss huấn luyện (tổng)"), ("mAP", "mAP val_seen (510 video)"), ("ArtAcc", "ArtAcc (%)"),
          ("OmniCosC", "OmniCosC (%)"), ("OmniR@1", "OmniR@1 (%)")]
for ax, (k, t) in zip(axs.flat, panels):
    for n, r, c in runs:
        ax.plot(r["epoch"], r[k], color=c, lw=2, marker="o", ms=3.5, label=n)
        if k != "loss":
            i = int(np.argmax(r[k])); ax.plot(r["epoch"][i], r[k][i], marker="o", ms=8, mfc="white", mec=c, mew=2)
    ax.set_title(t, loc="left"); ax.set_xlabel("epoch"); ax.set_xticks(range(1, 16, 2))
axs.flat[0].text(0.98, 0.95, "run1 chưa có loss InfoNCE\nnên tổng loss thấp hơn", transform=axs.flat[0].transAxes, ha="right", va="top", fontsize=8, color=TXT2)
axs.flat[-1].axis("off")
h, l = axs.flat[0].get_legend_handles_labels()
axs.flat[-1].legend(h, l, loc="center left", fontsize=9.5, title="run (vòng rỗng = epoch tốt nhất)", title_fontsize=9)
fig.suptitle("Đường huấn luyện của 4 run tiêu biểu", x=0.01, ha="left", fontweight="bold", fontsize=13)
fig.tight_layout()
save(fig, f"{TOUT}/t1_curves")

# t2: per-loss components of run4 (has every loss term)
keys = [k for k in run4_hist[0] if k.endswith(("_loss", "_kd", "_cos", "_nce")) and k != "final_loss"]
nc = 4; nr = int(np.ceil(len(keys) / nc))
fig, axs = plt.subplots(nr, nc, figsize=(12, 2.3 * nr), sharex=True)
for ax, k in zip(axs.flat, keys):
    ax.plot([e["epoch"] for e in run4_hist], [e[k] for e in run4_hist], color=BLUE, lw=2, marker="o", ms=3)
    ax.set_title(k, loc="left", fontsize=10)
for ax in axs.flat[len(keys):]: ax.axis("off")
for ax in axs[-1]: ax.set_xlabel("epoch"); ax.set_xticks(range(1, 12, 2))
fig.suptitle("Từng thành phần loss theo epoch (run4)", x=0.01, ha="left", fontweight="bold", fontsize=13)
fig.tight_layout()
save(fig, f"{TOUT}/t2_loss_components_run4")

# t3: progression run1..24 (README section 3)
tbl = {}
for l in open(f"{R}/documents/README.md", encoding="utf-8"):
    m = re.match(r"\|\s*\**run(\d+)\**\s*\|\s*([\d–-]+)\s*\|\s*\**([\d,]+)\**\s*\|\s*([\d,*–-]+)\s*\|\s*([\d,]+)\s*\|\s*([\d,]+)\s*\|\s*([\d,]+)\s*\|", l)
    if m:
        f = lambda s: float(s.replace(",", "."))
        tbl[int(m[1])] = dict(mAP=f(m[3]), ArtAcc=f(m[5]), OmniCosC=f(m[6]), R1=f(m[7]))
assert sorted(tbl) == list(range(1, 25)), sorted(tbl)
xs = np.arange(1, 25); drop = {3, 5}  # stopped early, not comparable
fig, axs = plt.subplots(3, 1, figsize=(11, 7.2), sharex=True)
for ax, (k, t) in zip(axs, [("mAP", "mAP val_seen 510 video (tốt nhất)"), ("OmniCosC", "OmniCosC (%)"), ("R1", "OmniR@1 (%)")]):
    v = np.array([tbl[i][k] for i in xs])
    ok = np.array([i not in drop for i in xs])
    ax.plot(xs[ok], v[ok], color=BLUE, lw=1.5, alpha=0.5)
    ax.plot(xs[ok], v[ok], "o", color=BLUE, ms=6)
    ax.plot(xs[~ok], v[~ok], "o", mfc="white", mec=TXT2, ms=6)
    ax.plot(14, tbl[14][k], "o", ms=12, mfc="none", mec=ORANGE, mew=2.2)
    ax.set_title(t, loc="left")
    if k == "mAP":
        ax.set_ylim(17, 35)
        for i, txt, dy in [(4, "InfoNCE +\nspan 6 tầng", 12), (13, "+ ridge", -20), (14, "mô hình (f)", 14),
                           (19, "step scoring", -20), (17, "iou_target='all'", 10)]:
            ax.annotate(txt, (i, tbl[i][k]), xytext=(0, dy), textcoords="offset points",
                        ha="center", va="bottom" if dy > 0 else "top", fontsize=8, color=TXT)
        ax.annotate("dừng sớm", (5, tbl[5][k]), xytext=(14, 0), textcoords="offset points", va="center", fontsize=8, color=TXT2)
    for b in (15.5,):
        ax.axvline(b, color="#bbbbbb", lw=1, ls="--")
axs[0].text(15.7, 18.2, "Colab A100 → (run16–24: 7.149 video, trừ run20)", fontsize=8, color=TXT2)
axs[-1].set_xticks(xs, [f"run{i}" for i in xs], rotation=60, fontsize=8.5)
fig.suptitle("Kết quả tốt nhất qua 24 run (vòng cam = run14, vòng rỗng = dừng sớm)", x=0.01, ha="left", fontweight="bold", fontsize=13)
fig.tight_layout()
save(fig, f"{TOUT}/t3_run_progression")

# t4: seeds (README section 4)
seeds = {"base\n(iou_target='pos')": {"510": [30.96, 31.55, 31.38], "600": [26.79, 27.18, 27.11]},
         "iouall\n(iou_target='all')": {"510": [32.18, 32.41, 32.68], "600": [27.93, 27.98, 28.24]}}
for g, v in seeds.items():
    for k in v: assert all(abs(a - tbl[r]["mAP"]) < 1e-6 for a, r in zip(v["510"], ([16, 21, 22] if g.startswith("base") else [17, 23, 24])))
fig, axs = plt.subplots(1, 2, figsize=(9, 3.2))
for ax, k in zip(axs, ("510", "600")):
    for j, (g, v) in enumerate(seeds.items()):
        c = BLUE if j == 0 else AQUA
        ax.plot([j] * 3, v[k], "o", color=c, ms=8, alpha=0.85)
        mu = np.mean(v[k]); ax.hlines(mu, j - 0.22, j + 0.22, color=c, lw=2.5)
        ax.text(j + 0.26, mu, f"TB {mu:.2f}", va="center", fontsize=9)
    ax.set_xticks([0, 1], list(seeds)); ax.set_xlim(-0.5, 1.8)
    ax.set_title(f"mAP val_seen ({k} video), 3 seed", loc="left"); ax.set_ylabel("mAP")
axs[1].text(0.0, -0.32, "* run17 trên 600 video là số suy ra từ trung bình 3 seed", transform=axs[1].transAxes, fontsize=7.5, color=TXT2)
fig.tight_layout()
save(fig, f"{TOUT}/t4_seeds")
