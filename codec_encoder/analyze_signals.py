"""Pilot 신호 분포와 정규화 후보를 비교한다 (Docker 이미지 beyond-codec 안에서 실행).

    python analyze_signals.py <출력 폴더> <기준 인코딩 폴더> [비교할 다른 해상도 폴더 ...]

기준 폴더로 마스크, 값 범위, 정규화 후보를 보고, 다른 폴더와는 224 로 바꾼 MV 의 크기가 맞는지 본다.
출력: signals.json, mv_distance.png, mv_normalization.png, residual.png
"""
import json
import sys
from pathlib import Path

import cv2
import matplotlib
import numpy as np
import torch

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from check_codec_env import read
from codec_signals import mv_fixed, mv_minmax, to_input
from cope_delta_encoder import MotionBranch, config_qwen3vl_2b

BLUE, ORANGE, INK, SUB, GRID = "#257de0", "#f47230", "#191919", "#666666", "#e7e7e7"
S = slice(2, None, 4)  # 224 화면에서 4화소마다 하나 (56x56)


def rank(x):
    return np.unique(x, return_inverse=True)[1].astype(float) if len(np.unique(x)) == len(x) else \
        np.array([(x < a).sum() + ((x == a).sum() - 1) / 2 for a in x])


def spearman(a, b):
    return round(float(np.corrcoef(rank(np.asarray(a)), rank(np.asarray(b)))[0, 1]), 3)


def load(folder):
    """프레임별 224 MV(56x56 표본), 마스크, 참조 거리, Residual 통계"""
    out = []
    for f in read(Path(folder) / "video.bin", skip=("residual", "motion_vector")):
        mv, mask, res = to_input(f)
        bh, bw = f["ref_idx"].shape[:2]
        yi, xi = [((np.arange(224) + .5) * b / 224).astype(int)[S] for b in (bh, bw)]
        y = f["residual_y"].astype(int) - 128
        out.append(dict(type=f["pict_type"], mv=mv, mask=mask, dist=(f["poc"] - f["ref_poc"][yi[:, None], xi[None]]),
                        hist=np.bincount((y + 128).ravel(), minlength=256), res=res[0],
                        e_full=float((y.astype(float) ** 2).mean()), e_224=float((res ** 2).mean()),
                        intra=float((f["ref_idx"] < 0).all(-1).mean())))
    return out


def sensitivity(mvs):
    """학습 전(임의 초기값 3개) Motion 분기가 입력에 얼마나 반응하는지. 절대 성능이 아니라 입력 크기의 적절성만 본다."""
    forms = {"A /224": lambda m: mv_fixed(m, 224), "fixed /16": mv_fixed, "B min-max": mv_minmax, "C raw": lambda m: m}
    rep = {}
    for name, fn in forms.items():
        x = torch.from_numpy(np.stack([fn(m) for m in mvs]).astype(np.float32))
        n = len(x)
        p = x.unfold(2, 16, 16).unfold(3, 16, 16).permute(0, 2, 3, 4, 5, 1).reshape(n, 196, -1)
        change, spread = [], []
        for seed in range(3):
            torch.manual_seed(seed)
            net = MotionBranch(config_qwen3vl_2b()).eval()
            with torch.no_grad():
                f, f0 = net.mlp(p), net.mlp(torch.zeros(1, p.shape[-1]))
                tok = net.xformer(f).reshape(n, -1)
            change.append(float((f - f0).norm(dim=-1).mean() / f0.norm()))
            spread.append(float((tok - tok.mean(0)).norm(dim=-1).mean() / tok.mean(0).norm()))
        rep[name] = dict(input_p99=round(float(np.percentile(x.abs().numpy(), 99)), 4), input_max=round(float(x.abs().max()), 3),
                         patch_feature_change_vs_zero=round(float(np.mean(change)), 4),
                         token_spread_across_frames=round(float(np.mean(spread)), 4))
    return rep


def style(ax, title, xlabel, ylabel):
    ax.set_title(title, loc="left", fontsize=11, color=INK)
    ax.set_xlabel(xlabel, color=SUB)
    ax.set_ylabel(ylabel, color=SUB)
    ax.tick_params(which="both", colors=SUB, length=0)
    ax.grid(axis="y", color=GRID, lw=.8)
    ax.set_axisbelow(True)
    for k, s in ax.spines.items():
        s.set_visible(k == "bottom")
        s.set_color("#c2c2c2")


def main():
    out, base, others = Path(sys.argv[1]), sys.argv[2], sys.argv[3:]
    out.mkdir(parents=True, exist_ok=True)
    fr = load(base)
    B = [f for f in fr if f["type"] != "I"]
    I = [f for f in fr if f["type"] == "I"]
    rep = dict(base=Path(base).name, frames=len(fr), i_frames=len(I), b_frames=len(B))

    # 1. 마스크
    m = np.array([f["mask"] for f in B])
    zero = np.array([[(f["mv"][2 * k:2 * k + 2] == 0).all(0) & f["mask"][k] for k in (0, 1)] for f in B])
    rep["mask"] = dict(
        i_any_reference=bool(any(f["mask"].any() for f in I)), i_any_mv=bool(any(f["mv"].any() for f in I)),
        b_both=round(float(m.all(1).mean()), 4), b_l0_only=round(float((m[:, 0] & ~m[:, 1]).mean()), 4),
        b_l1_only=round(float((~m[:, 0] & m[:, 1]).mean()), 4), b_none_intra=round(float((~m.any(1)).mean()), 4),
        b_missing_slots=round(float((~m).mean()), 4), b_zero_motion_slots=round(float(zero.mean()), 4),
        b_frames_with_intra_blocks=int(sum(f["intra"] > 0 for f in B)))

    # 2. MV 크기와 참조 거리
    mag, dist, vel = [], [], []
    for f in B:
        for k in (0, 1):
            v = f["mask"][k][S, S]
            x = np.linalg.norm(f["mv"][2 * k:2 * k + 2][:, S, S], axis=0)[v]
            d = np.abs(f["dist"][..., k][v])
            mag.append(x), dist.append(d), vel.append(x / d)
    mag, dist, vel = map(np.concatenate, (mag, dist, vel))
    comp = np.abs(np.concatenate([f["mv"].ravel() for f in B]))
    rep["mv_224px"] = dict(magnitude_percentiles={p: round(float(np.percentile(mag, p)), 3) for p in (50, 90, 99, 99.9, 100)},
                           max_component=round(float(comp.max()), 2),
                           a_component_p99=round(float(np.percentile(comp, 99) / 224), 4),
                           a_component_max=round(float(comp.max() / 224), 4))
    ds = [int(d) for d in np.unique(dist)]
    rep["mv_by_distance"] = {d: dict(share=round(float((dist == d).mean()), 3),
                                     mean_px=round(float(mag[dist == d].mean()), 3),
                                     mean_px_per_frame=round(float(vel[dist == d].mean()), 3)) for d in ds}

    # 3. 정규화 후보: 움직임 0 이 어디로 가는가, 1 화소가 얼마가 되는가, 프레임 사이 크기 순서가 남는가
    zb, unit, moves, a_, b_, v_ = [], [], [], [], [], []
    for f in B:
        mv = f["mv"]
        lo, hi = float(mv.min()), float(mv.max())
        if hi - lo <= 1e-6:
            continue
        zb.append(-2 * lo / (hi - lo) - 1)
        unit.append(2 / (hi - lo))
        k = np.repeat(f["mask"], 2, 0)
        speed = [np.linalg.norm(mv[2 * c:2 * c + 2][:, S, S], axis=0)[f["mask"][c][S, S]]
                 / np.abs(f["dist"][..., c][f["mask"][c][S, S]]) for c in (0, 1)]
        v_.append(float(np.concatenate(speed).mean()))
        a_.append(float(np.abs(mv_fixed(mv, 224))[k].mean()))
        b_.append(float(np.abs(mv_minmax(mv))[k].mean()))
        moves.append(float(np.abs(mv)[k].mean()))
    zb, unit = np.array(zb), np.array(unit)
    rep["normalization"] = dict(
        frames=len(zb), b_zero_maps_to={p: round(float(np.percentile(zb, p)), 3) for p in (0, 10, 50, 90, 100)},
        b_frames_zero_off_by_0_1=round(float((np.abs(zb) > .1).mean()), 3),
        b_one_px_becomes={p: round(float(np.percentile(unit, p)), 4) for p in (0, 10, 50, 90, 100)},
        b_one_px_max_over_min=round(float(unit.max() / unit.min()), 1), a_one_px_becomes=round(1 / 224, 5),
        frame_order_a_vs_motion=spearman(a_, moves), frame_order_b_vs_motion=spearman(b_, moves),
        frame_order_a_vs_speed=spearman(a_, v_), frame_order_b_vs_speed=spearman(b_, v_))

    rep["sensitivity_untrained"] = sensitivity([f["mv"] for f in B[::6]])

    # 4. Residual
    hb, hi_ = sum(f["hist"] for f in B), sum(f["hist"] for f in I)

    def res_stat(h, fs):
        c, x = np.cumsum(h) / h.sum(), np.arange(256) - 128
        return dict(zero=round(float(h[128] / h.sum()), 4), mean=round(float((h * x).sum() / h.sum()), 4),
                    std=round(float(np.sqrt((h * x ** 2).sum() / h.sum())), 3),
                    p0_1_p99_9=[int(x[np.searchsorted(c, q)]) for q in (.001, .999)],
                    min_max=[int(x[h > 0][0]), int(x[h > 0][-1])],
                    clipped_ppm=round(float((h[0] + h[255]) / h.sum() * 1e6), 2),
                    worst_frame_clipped_ppm=round(max(float((f["hist"][0] + f["hist"][255]) / f["hist"].sum() * 1e6) for f in fs), 1),
                    energy_kept_at_224=round(sum(f["e_224"] for f in fs) / sum(f["e_full"] for f in fs), 3))

    rep["residual"] = dict(B=res_stat(hb, B), I=res_stat(hi_, I))

    # 5. 다른 해상도와 비교: 같은 자리, 같은 참조를 쓴 L0 만
    rep["resize"] = {}
    for o in others:
        w = json.loads((Path(o) / "encode_info.json").read_text())
        wb = json.loads((Path(base) / "encode_info.json").read_text())
        fix, raw = [[], []], [[], []]
        for f, g in zip(fr, load(o)):
            v = f["mask"][0][S, S] & g["mask"][0][S, S] & (f["dist"][..., 0] == g["dist"][..., 0])
            for c in (0, 1):
                a, b = f["mv"][c, S, S][v], g["mv"][c, S, S][v]
                k = (np.abs(a) + np.abs(b) >= 2) & (a != 0)  # 한쪽 크기로만 고르면 비율이 치우친다
                fix[c].append(b[k] / a[k])
                side = ("width", "height")[c]
                raw[c].append(b[k] / a[k] * w[side] / wb[side])
        rep["resize"][Path(o).name] = {n: dict(ratio_after=round(float(np.median(np.concatenate(fix[c]))), 3),
                                               ratio_before=round(float(np.median(np.concatenate(raw[c]))), 3),
                                               blocks=int(sum(map(len, fix[c])))) for c, n in enumerate("xy")}
    (out / "signals.json").write_text(json.dumps(rep, indent=1))
    print(json.dumps(rep, indent=1))

    # 그림 (이미지 안에 한글 글꼴이 없어 영어로 쓴다)
    plt.rcParams.update({"font.size": 9, "figure.dpi": 150, "axes.facecolor": "white"})
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.4))
    for a, key, t, yl in ((ax[0], "mean_px", "MV grows with reference distance", "Mean MV length (px at 224)"),
                          (ax[1], "mean_px_per_frame", "Divided by distance: px per frame", "Mean MV length per frame (px at 224)")):
        v = [rep["mv_by_distance"][d][key] for d in ds]
        bars = a.bar([str(d) for d in ds], v, color=BLUE, width=.55)
        a.margins(y=.12)
        a.bar_label(bars, [f"{x:.2f}" for x in v], color=INK, padding=2)
        style(a, t, "Reference distance (frames)", yl)
    fig.tight_layout()
    fig.savefig(out / "mv_distance.png")

    fig, ax = plt.subplots(1, 2, figsize=(9, 3.4))
    ax[0].hist(zb, bins=np.linspace(-1, 1, 41), color=ORANGE, rwidth=.9)
    ax[0].axvline(0, color=BLUE, lw=2)
    ax[0].set_ylim(top=ax[0].get_ylim()[1] * 1.12)
    ax[0].text(.03, .97, "A (image size): always 0", transform=ax[0].get_xaxis_transform(), va="top", color=INK)
    style(ax[0], "B (min-max): value given to zero motion", "Normalized value", "Frames")
    ax[1].hist(np.log10(unit), bins=30, color=ORANGE, rwidth=.9)
    ticks = [t for t in (.01, .02, .05, .1, .2, .5, 1, 2, 4) if unit.min() * .8 <= t <= unit.max() * 1.2]
    ax[1].set_xticks(np.log10(ticks), [str(t) for t in ticks])
    style(ax[1], f"B: what 1 px becomes (A: always {1 / 224:.4f})", "Normalized value, log scale", "Frames")
    fig.tight_layout()
    fig.savefig(out / "mv_normalization.png")

    fig, ax = plt.subplots(figsize=(6, 3.4))
    x = np.arange(256) - 128
    for h, c, n in ((hb, BLUE, "B-frames"), (hi_, ORANGE, "I-frames")):
        y = h / h.sum()
        ax.plot(x[y > 0], y[y > 0], color=c, lw=2, label=n)
    ax.set_yscale("log")
    ax.legend(frameon=False, labelcolor=INK)
    style(ax, "Residual Y values (encoded size)", "Residual value (128 removed)", "Share of pixels, log scale")
    fig.tight_layout()
    fig.savefig(out / "residual.png")


if __name__ == "__main__":
    main()
