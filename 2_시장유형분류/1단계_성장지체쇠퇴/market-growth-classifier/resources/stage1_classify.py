"""시장 유형 분류 1단계: 성장 / 지체 / 쇠퇴 (market-growth-classifier 스킬용)

장소라 외(2023, 대한건축학회) DTW K-means 상권 분류 방식을 따르되, 매출 대신 영업점포 추세 + 공실률을 쓴다.

사용법
  python stage1_classify.py --input <통합데이터 .xlsx/.csv> --output <저장 폴더> [--k 4] [--seeds 20]

입력: market-dataset-builder 스킬이 만든 통합데이터 (market_code, market_name, sido, sigungu, open_YYYY, total_YYYY 열)
출력: 1단계_분류결과.xlsx, 1단계_보고서.md, 1단계_군집그림.png
"""
import argparse
import re
import sys
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
from sklearn.metrics import silhouette_score as sk_sil
from tslearn.clustering import TimeSeriesKMeans, silhouette_score as ts_sil
from tslearn.utils import to_time_series_dataset

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8")
for f in ("Malgun Gothic", "AppleGothic", "NanumGothic", "Noto Sans CJK KR"):
    if any(f == x.name for x in matplotlib.font_manager.fontManager.ttflist):
        plt.rcParams["font.family"] = f
        break
plt.rcParams["axes.unicode_minus"] = False

# 판정 기준 (REFERENCE.md 3절)
SPIKE_JUMP = 1.4        # 앞뒤 해 모두와 40% 넘게 차이 + 방향 반대 → 스파이크
SHIFT_STEP = 1.5        # 한 해 변화 1.5배 초과
SHIFT_SHARE = 0.8       # 그 변화가 전체 변화의 80% 이상 → 수준이동(판정 보류)
GROW, SHRINK, VACANT = 1.05, 0.70, 0.20
LOW_VAC_NOTE = 0.10


def label(p):
    """군집 중앙값으로 라벨."""
    if p["점포비율_중앙값"] > GROW:
        return "성장", "성장"
    if p["점포비율_중앙값"] < SHRINK:
        return "쇠퇴", "쇠퇴(점포 감소형)"
    if p["공실률_끝_중앙값"] >= VACANT:
        return "쇠퇴", "쇠퇴(만성 공실형)"
    return "지체", "지체"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--k", type=int, default=4)
    ap.add_argument("--seeds", type=int, default=20)
    a = ap.parse_args()
    out_dir = Path(a.output)
    out_dir.mkdir(parents=True, exist_ok=True)
    src = Path(a.input)
    d = pd.read_excel(src) if src.suffix.lower() in (".xlsx", ".xls") else pd.read_csv(src, encoding="utf-8-sig")

    Y = sorted(int(c[5:]) for c in d.columns if re.fullmatch(r"open_\d{4}", c))
    if len(Y) < 4 or any(f"total_{y}" not in d.columns for y in Y):
        raise SystemExit("[오류] 입력 파일에 open_YYYY / total_YYYY 연도별 열이 4년 이상 있어야 합니다.")
    S, E = Y[0], Y[-1]
    op = d[[f"open_{y}" for y in Y]].to_numpy(float)
    tot = d[[f"total_{y}" for y in Y]].to_numpy(float)

    # 1. 스파이크 → 결측
    lg = np.log2(np.where(op > 0, op, np.nan))
    J = np.log2(SPIKE_JUMP)
    spike = np.zeros_like(op, dtype=bool)
    for t in range(1, len(Y) - 1):
        d1, d2 = lg[:, t] - lg[:, t - 1], lg[:, t] - lg[:, t + 1]
        spike[:, t] = (np.abs(d1) > J) & (np.abs(d2) > J) & (np.sign(d1) == np.sign(d2))
    op = np.where(spike, np.nan, op)
    tot = np.where(spike, np.nan, tot)
    vac = (tot - op) / tot

    # 2. 수준이동 → 판정 보류
    lg2 = pd.DataFrame(np.where(spike, np.nan, lg)).ffill(axis=1)
    steps = lg2.diff(axis=1).iloc[:, 1:].abs()
    total_change = (lg2.iloc[:, -1] - lg2.bfill(axis=1).iloc[:, 0]).abs()
    level_shift = ((steps.max(axis=1) > np.log2(SHIFT_STEP)) & (steps.max(axis=1) >= SHIFT_SHARE * total_change)).to_numpy()
    shift_year = steps.fillna(-1).idxmax(axis=1).map(lambda i: Y[i]).where(level_shift).to_numpy()

    # 3. 입력 시계열: 점포 추세 log2(해당 연도 ÷ 시작 연도) + 공실률, 각각 표준화
    base = np.where(~np.isnan(op[:, 0]), op[:, 0], op[:, 1])
    trend = np.log2(op / base[:, None])
    lo, hi = np.nanpercentile(trend, [1, 99])
    trend = np.clip(trend, lo, hi)
    keep = ~level_shift
    KI = np.where(keep)[0]
    z = lambda x: (x - np.nanmean(x[keep])) / np.nanstd(x[keep])
    ch1, ch2 = z(trend), z(vac)
    X_dtw = to_time_series_dataset([np.column_stack([ch1[i, m], ch2[i, m]])
                                    for i in KI for m in [~np.isnan(ch1[i]) & ~np.isnan(ch2[i])]])
    fill = lambda x: pd.DataFrame(x).interpolate(axis=1, limit_area="inside").ffill(axis=1).bfill(axis=1).to_numpy()
    X_euc = np.stack([fill(ch1[KI]), fill(ch2[KI])], axis=2)

    # 4. 시장별 지표
    last = pd.DataFrame(op).ffill(axis=1).iloc[:, -1].to_numpy()
    r = pd.DataFrame({"점포_시작": base, "점포_끝": last, "점포비율": last / base,
                      "공실률_시작": np.where(~np.isnan(vac[:, 0]), vac[:, 0], vac[:, 1]),
                      "공실률_끝": pd.DataFrame(vac).ffill(axis=1).iloc[:, -1].to_numpy()})
    yrs = np.array(Y, float)
    r["추세기울기"] = [np.polyfit(yrs[~np.isnan(t)], t[~np.isnan(t)], 1)[0] if (~np.isnan(t)).sum() >= 2 else np.nan
                    for t in trend]

    def profile(lab_ki):
        cl_ = np.full(len(d), -1)
        cl_[KI] = lab_ki
        rr = r.assign(군집=cl_)
        pr = (rr[rr["군집"] >= 0].groupby("군집")
              .agg(시장수=("점포비율", "size"), 점포비율_중앙값=("점포비율", "median"),
                   공실률_시작_중앙값=("공실률_시작", "median"), 공실률_끝_중앙값=("공실률_끝", "median"),
                   추세기울기_중앙값=("추세기울기", "median")))
        pr[["1단계", "1단계_세부"]] = pr.apply(lambda p: pd.Series(label(p)), axis=1)
        return cl_, pr

    # 5. K-means vs DTW K-means, k = 2~6, 초기값 여러 번 → SSE 최소 해
    rows, labels, runs = [], {}, {}
    for k in range(2, 7):
        for name, X, metric in [("K-means", X_euc, "euclidean"), ("DTW K-means", X_dtw, "dtw")]:
            fits = []
            for sd in range(a.seeds):
                km = TimeSeriesKMeans(n_clusters=k, metric=metric, n_init=1, max_iter=50, random_state=sd)
                fits.append((km.fit(X).inertia_, km.labels_.copy()))
            best_sse, lab = min(fits, key=lambda f: f[0])
            sil = sk_sil(X.reshape(len(X), -1), lab) if metric == "euclidean" else ts_sil(X, lab, metric="dtw")
            rows.append({"모형": name, "k": k, "SSE": round(best_sse, 3), "실루엣": round(sil, 3),
                         "군집 크기": " / ".join(map(str, np.bincount(lab)))})
            labels[(name, k)], runs[(name, k)] = lab, fits
            print(f"{name} k={k} SSE={best_sse:.3f} 실루엣={sil:.3f}", flush=True)
    met = pd.DataFrame(rows)

    cl, prof = profile(labels[("DTW K-means", a.k)])
    r["군집"] = cl
    final_lab = r.loc[KI, "군집"].map(prof["1단계_세부"]).to_numpy()
    agree = []
    for sse, lab in runs[("DTW K-means", a.k)]:
        _, pr = profile(lab)
        agree.append((sse, (pd.Series(lab).map(pr["1단계_세부"]).to_numpy() == final_lab).mean()))
    agree = pd.DataFrame(agree, columns=["SSE", "라벨일치율"]).sort_values("SSE")

    # 6. 시장별 결과표
    out = d[["market_code", "market_name", "sido", "sigungu"]].copy()
    out["1단계"] = r["군집"].map(prof["1단계"]).fillna("판정 보류")
    out["1단계_세부"] = r["군집"].map(prof["1단계_세부"]).fillna("판정 보류(점포수 수준이동)")
    out["군집"] = np.where(cl >= 0, cl, np.nan)
    shift_memo = pd.Series(shift_year).map(lambda y: f"{int(y)}년에 점포수 급변(집계 기준 변경 추정)" if y == y else "")
    out["메모"] = np.select(
        [level_shift, ((out["1단계_세부"] == "쇠퇴(점포 감소형)") & (r["공실률_끝"] < LOW_VAC_NOTE)).to_numpy()],
        [shift_memo.to_numpy(), "공실률 낮음: 점포 통합 가능성"], "")
    out["영업점포_시작"], out["영업점포_끝"] = r["점포_시작"], r["점포_끝"]
    out["영업점포_비율(끝÷시작)"] = r["점포비율"].round(3)
    out["공실률_시작"], out["공실률_끝"] = r["공실률_시작"].round(3), r["공실률_끝"].round(3)
    out["점포추세_연기울기"] = r["추세기울기"].round(4)
    out["스파이크_연도"] = [", ".join(str(Y[j]) for j in np.where(spike[i])[0]) for i in range(len(d))]
    out["수준이동_연도"] = pd.Series(shift_year).map(lambda y: int(y) if y == y else np.nan)
    order = {"성장": 0, "지체": 1, "쇠퇴": 2, "판정 보류": 3}
    out = out.sort_values(["1단계", "1단계_세부", "sido", "market_name"],
                          key=lambda s: s.map(order) if s.name == "1단계" else s)
    summary = (out.groupby(["1단계", "1단계_세부"]).size().rename("시장 수").reset_index()
               .sort_values("1단계", key=lambda s: s.map(order)))

    from openpyxl.styles import Font
    from openpyxl.utils import get_column_letter
    with pd.ExcelWriter(out_dir / "1단계_분류결과.xlsx", engine="openpyxl") as w:
        out.to_excel(w, index=False, sheet_name="시장별 결과")
        summary.to_excel(w, index=False, sheet_name="요약")
        prof.reset_index().round(3).to_excel(w, index=False, sheet_name="군집 특성")
        met.to_excel(w, index=False, sheet_name="모형 비교(k)")
        for ws in w.sheets.values():
            for c in ws[1]:
                c.font = Font(bold=True)
            for i, c in enumerate(ws[1], 1):
                ws.column_dimensions[get_column_letter(i)].width = max(10, min(30, len(str(c.value)) * 2))
            ws.freeze_panes = "C2" if ws.title == "시장별 결과" else "A2"
            ws.auto_filter.ref = ws.dimensions

    # 7. 그림
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.6))
    for name, mk in [("K-means", "o--"), ("DTW K-means", "s-")]:
        s = met[met["모형"] == name]
        ax[0].plot(s["k"], s["SSE"], mk, label=name)
        ax[1].plot(s["k"], s["실루엣"], mk, label=name)
    ax[0].set_title("k별 SSE (엘보)")
    ax[1].set_title("k별 실루엣 점수")
    for x in ax[:2]:
        x.set_xlabel("군집 수 k"); x.set_xticks(range(2, 7)); x.legend(); x.grid(alpha=.3)
        x.axvline(a.k, color="#c2410c", alpha=.4)
    colors = {"성장": "#0f766e", "지체": "#6b665d", "쇠퇴(점포 감소형)": "#c2410c", "쇠퇴(만성 공실형)": "#7c3aed"}
    idx = 100 * op / base[:, None]
    for c, p in prof.iterrows():
        ax[2].plot(Y, np.nanmedian(idx[cl == c], axis=0), "-o", color=colors[p["1단계_세부"]],
                   label=f"{p['1단계_세부']} ({int(p['시장수'])}곳)")
    ax[2].axhline(100, color="#999", lw=.8)
    ax[2].set_title(f"그룹별 영업점포 지수 중앙값 ({S}=100)"); ax[2].legend(fontsize=9); ax[2].grid(alpha=.3)
    fig.tight_layout()
    fig.savefig(out_dir / "1단계_군집그림.png", dpi=150)

    # 8. 보고서
    dtw = met[met["모형"] == "DTW K-means"].set_index("k")
    euc = met[met["모형"] == "K-means"].set_index("k")
    sse_lower = all(dtw.loc[k, "SSE"] < euc.loc[k, "SSE"] for k in range(2, 7))
    sil_higher = [k for k in range(2, 7) if dtw.loc[k, "실루엣"] > euc.loc[k, "실루엣"]]
    drops = {k: round(dtw.loc[k - 1, "SSE"] - dtw.loc[k, "SSE"], 3) for k in range(3, 7)}
    best_sil_k = int(dtw.loc[3:6, "실루엣"].idxmax())
    top = agree.head(5)
    rep = lambda lab: ", ".join(out.loc[out["1단계_세부"] == lab].sort_values("영업점포_시작", ascending=False)["market_name"].head(5))
    L = ["# 시장 유형 분류 1단계 보고서 · 성장 / 지체 / 쇠퇴", "",
         f"- 입력: {src.name} (표본 {len(d):,}곳), 분석 기간 {S}~{E}년",
         "- 방법: 장소라 외(2023) DTW K-means 상권 분류를 따르되, 매출 대신 영업점포 추세 + 공실률 사용", "",
         "## 1. 전처리",
         f"- 스파이크(한 해만 앞뒤보다 40% 넘게 튐) {int(spike.sum())}개 관측을 빈 값으로 처리",
         f"- 수준이동(한 해에 1.5배 넘게 변하고 그 변화가 전체 변화의 80% 이상) {int(level_shift.sum())}곳 → 판정 보류, 군집 학습에서 제외",
         f"- 군집 학습 대상 {len(KI):,}곳", "",
         "## 2. 모형과 군집 수 선택", "", "| 모형 | k | SSE | 실루엣 | 군집 크기 |", "|---|---|---|---|---|"]
    L += [f"| {x['모형']} | {x['k']} | {x['SSE']} | {x['실루엣']} | {x['군집 크기']} |" for _, x in met.iterrows()]
    L += ["",
          f"- 모형: SSE는 {'모든 k에서' if sse_lower else '일부 k에서만'} DTW가 더 작음. 실루엣은 k = {', '.join(map(str, sil_higher))}에서 DTW가 더 높음.",
          f"- 채택: DTW K-means k = {a.k} (실루엣 {dtw.loc[a.k, '실루엣']}).",
          f"  - k = 3~6 중 실루엣 최고는 k = {best_sil_k} ({dtw.loc[best_sil_k, '실루엣']}).",
          "  - SSE 감소폭: " + ", ".join(f"{k - 1}→{k} {v}" for k, v in drops.items()),
          f"- 초기값에 따라 결과가 달라지는 K-means 특성 때문에 k마다 {a.seeds}번 시도하고 SSE가 가장 작은 해를 채택.",
          f"- 안정성: SSE 하위 5개 해의 라벨이 채택한 해와 같은 비율 {', '.join(f'{x:.1%}' for x in top['라벨일치율'])}.", "",
          "## 3. 군집 특성과 라벨", "",
          "| 군집 | 시장 수 | 점포비율 중앙값 | 공실률(시작) | 공실률(끝) | 라벨 |", "|---|---|---|---|---|---|"]
    L += [f"| {c} | {int(p['시장수'])} | {p['점포비율_중앙값']:.3f} | {p['공실률_시작_중앙값']:.1%} | {p['공실률_끝_중앙값']:.1%} | {p['1단계_세부']} |"
          for c, p in prof.iterrows()]
    L += ["", "- 라벨 기준(군집 중앙값): 점포비율 > 1.05 성장 / < 0.70 쇠퇴(점포 감소형) / 끝 공실률 ≥ 20% 쇠퇴(만성 공실형) / 그 외 지체", "",
          "## 4. 결과", "", "| 1단계 | 세부 | 시장 수 |", "|---|---|---|"]
    L += [f"| {x} | {y} | {z_} |" for x, y, z_ in summary.itertuples(index=False)]
    L += ["", f"- 쇠퇴(점포 감소형) 중 공실률 10% 미만 {int((out['메모'] == '공실률 낮음: 점포 통합 가능성').sum())}곳: "
          "'점포 통합 가능성' 메모 (점포는 줄었지만 빈 점포가 적어 가게 통합·대형화일 수 있음)", "",
          "## 5. 그룹별 대표 시장 (시작 점포 수 큰 순)", ""]
    L += [f"- **{lab}**: {rep(lab)}" for lab in ["성장", "지체", "쇠퇴(점포 감소형)", "쇠퇴(만성 공실형)", "판정 보류(점포수 수준이동)"]
          if (out["1단계_세부"] == lab).any()]
    L += ["", "## 6. 해석 시 주의",
          "- 점포 수는 시장이 스스로 보고한 값이라 집계 방식 차이가 섞일 수 있음 (수준이동 시장을 판정 보류로 둔 이유).",
          "- 매출이 아니라 점포 수·공실률 기준이므로 '장사가 잘되는지'가 아니라 '시장 규모가 커지는지·비는지'를 나타냄.",
          "- 판정 보류 시장도 2단계(4유형)는 진행하고, 교차표에서는 따로 표시."]
    (out_dir / "1단계_보고서.md").write_text("\n".join(L), encoding="utf-8")
    print(summary.to_string(index=False))
    print(prof.round(3).to_string())


if __name__ == "__main__":
    main()
