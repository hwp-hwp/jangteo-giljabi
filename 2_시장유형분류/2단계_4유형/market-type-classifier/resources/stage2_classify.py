"""시장 유형 분류 2단계: 4유형 (관광지형 / 생활장보기형 / 먹거리·외식형 / 전문상품 목적구매형) + 1단계 교차

사용법
  python stage2_classify.py --input <통합데이터.xlsx|csv> --tourism <관광_근거.csv> --output <저장 폴더>
                            [--stage1 <1단계_분류결과.xlsx>]

- 관광지형: 관광_근거.csv의 근거 종류 수가 TOUR_MIN(2) 이상인 시장 (웹 검색 근거만으로 판정)
- 나머지: 시장 안 업종 비중(in_C01~C14)을 3기능군으로 묶어 특화도(LQ) 최대 기능군 = 주유형
- --stage1을 주면 1단계(성장/지체/쇠퇴/판정 보류)와 교차표를 만든다.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.stdout.reconfigure(encoding="utf-8")

GROUPS = {
    "생활장보기형": ["C01", "C02", "C03", "C04", "C14"],
    "먹거리·외식형": ["C05", "C06", "C07", "C08", "C09"],
    "전문상품 목적구매형": ["C10", "C11", "C12", "C13"],
}
EVID = ["근거1_영문위키", "근거2_트립어드바이저", "근거3_해외여행플랫폼", "근거4_VisitKorea", "근거5_외국어가이드"]
TOUR_MIN = 2        # 관광 근거 종류 2개 이상 → 관광지형
MIX_RATIO = 1.2     # 1위 LQ ÷ 2위 LQ < 1.2 → 부유형 병기
LOW_N = 10          # 시장 안 업체 10곳 미만 → 신뢰도 낮음
NONE = "유형 미정(업종 자료 없음)"
S_ORDER = ["성장", "지체", "쇠퇴", "판정 보류"]
T_ORDER = ["관광지형"] + list(GROUPS) + [NONE]


def read_any(p):
    p = Path(p)
    return pd.read_csv(p, encoding="utf-8-sig") if p.suffix.lower() == ".csv" else pd.read_excel(p)


def load(a):
    d = read_any(a.input)
    need = ["market_code", "market_name", "sido", "sigungu", "stores_in_market"]
    miss = [c for c in need if c not in d.columns]
    inc = [c for c in d.columns if c.startswith("in_C")]
    if miss or len(inc) < 14:
        sys.exit(f"통합데이터 열 부족: {miss or ''} in_C 열 {len(inc)}개 (14개 필요)")

    tour = pd.read_csv(a.tourism, encoding="utf-8-sig", dtype={"market_code": str})
    if "근거수" not in tour.columns:
        have = [c for c in EVID if c in tour.columns]
        if not have:
            sys.exit("관광_근거.csv에 '근거수' 또는 근거1~5 열이 없습니다.")
        tour["근거수"] = tour[have].notna().sum(axis=1)
    unk = set(tour.market_code) - set(d.market_code)
    if unk:
        print(f"[주의] 관광_근거.csv의 시장코드 {len(unk)}개가 통합데이터에 없음: {sorted(unk)[:5]}")
    tour = tour.groupby("market_code", as_index=False)["근거수"].max()

    s1 = None
    if a.stage1:
        s1 = pd.read_excel(a.stage1, sheet_name="시장별 결과")[["market_code", "1단계", "1단계_세부"]]
    return d, tour, s1


def classify(d, tour):
    d = d.merge(tour, on="market_code", how="left")
    d["근거수"] = d["근거수"].fillna(0).astype(int)
    is_tour = d["근거수"] >= TOUR_MIN

    cols = {c[3:6]: c for c in d.columns if c.startswith("in_C")}
    has_ind = d[list(cols.values())].notna().all(axis=1) & (d["stores_in_market"] > 0)
    raw = pd.DataFrame({g: d[[cols[c] for c in cs]].sum(axis=1) for g, cs in GROUPS.items()})
    share = raw.div(raw.sum(axis=1), axis=0)

    # 기준집단 = 관광지형이 아니면서 업종 자료가 있는 시장, 업체 수로 합산한 비중
    ref = ~is_tour & has_ind
    cnt = share.mul(d["stores_in_market"], axis=0)
    ref_share = cnt[ref].sum() / cnt[ref].sum().sum()
    lq = share / ref_share

    arr = lq.to_numpy()
    order = np.argsort(-np.nan_to_num(arr, nan=-1), axis=1)
    names = np.array(list(GROUPS))
    top1, top2 = names[order[:, 0]], names[order[:, 1]]
    v = -np.sort(-np.nan_to_num(arr, nan=0), axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = np.where(v[:, 1] > 0, v[:, 0] / v[:, 1], np.nan)  # 2위가 0이면 단일 기능군 시장 → 빈칸

    r = d[["market_code", "market_name", "sido", "sigungu"]].copy()
    r["2단계"] = np.where(is_tour, "관광지형", np.where(has_ind, top1, NONE))
    r["부유형"] = np.where(~is_tour & has_ind & (ratio < MIX_RATIO), top2, "")
    r["LQ_기능군"] = np.where(has_ind, top1, "")
    r["신뢰도"] = np.where(~has_ind, "", np.where(d["stores_in_market"] < LOW_N, "낮음(업체 10곳 미만)", "보통"))
    r["관광_근거수"] = d["근거수"]
    r["시장안_업체수"] = d["stores_in_market"]
    for g in GROUPS:
        r[f"비중_{g}"] = share[g].round(3)
    for g in GROUPS:
        r[f"LQ_{g}"] = lq[g].round(3)
    r["LQ_1위÷2위"] = np.round(ratio, 3)
    return r, ref_share


def cross_tables(r):
    cross = pd.crosstab(r["1단계"], r["2단계"]).reindex(index=S_ORDER, columns=T_ORDER, fill_value=0)
    cross["합계"] = cross.sum(axis=1)
    cross.loc["합계"] = cross.sum()

    def rep(sub, n=3):
        s = sub.sort_values("시장안_업체수", ascending=False).head(n)
        return ", ".join(f"{m}({sd})" for m, sd in zip(s["market_name"], s["sido"]))
    rows = [{"1단계": a, "2단계": b, "시장 수": len(s), "대표 시장(업체 수 큰 순)": rep(s)}
            for (a, b), s in r.groupby(["1단계", "2단계"])]
    reps = pd.DataFrame(rows)
    reps["_a"] = reps["1단계"].map({k: i for i, k in enumerate(S_ORDER)})
    reps["_b"] = reps["2단계"].map({k: i for i, k in enumerate(T_ORDER)})
    reps = reps.sort_values(["_a", "_b"]).drop(columns=["_a", "_b"])
    return cross, reps


def md_table(df):
    cols = [str(c) for c in df.columns]
    out = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for _, row in df.iterrows():
        out.append("| " + " | ".join(str(x) for x in row.tolist()) + " |")
    return "\n".join(out)


def report(r, ref_share, cross, tour_n, tour_y, out_dir):
    vc = r["2단계"].value_counts()
    x = r[r["2단계"].isin(GROUPS)]
    mix = x[x["부유형"] != ""]
    low = r["신뢰도"].str.startswith("낮음")
    single = int((r["LQ_기능군"] != "").sum() - r["LQ_1위÷2위"].notna().sum())
    L = ["# 2단계 · 4유형 분류 결과", "", f"표본 {len(r):,}곳 / 실행: `stage2_classify.py`", "", "## 1. 결과 요약", "",
         "| 2단계 유형 | 시장 수 | 정하는 방법 |", "|---|---|---|",
         f"| 관광지형 | {vc.get('관광지형', 0)} | 웹 검색 근거 {TOUR_MIN}종류 이상 |"]
    for g in GROUPS:
        L.append(f"| {g} | {vc.get(g, 0)} | {g[:-1] if g.endswith('형') else g} 기능군 LQ 1위 |")
    L += [f"| {NONE} | {vc.get(NONE, 0)} | 시장 안 업종 자료 없음 |", "",
          f"- 부유형 병기(1위 LQ ÷ 2위 LQ < {MIX_RATIO}): {len(mix)}곳"]
    for g in GROUPS:
        sub = mix[mix["2단계"] == g]["부유형"].value_counts()
        L.append(f"  - {g} {int(sub.sum())}곳 (" + ", ".join(f"+{k} {v}" for k, v in sub.items()) + ")")
    L += [f"- 신뢰도 낮음(시장 안 업체 {LOW_N}곳 미만): {int(low.sum())}곳 (관광지형 {int((low & (r['2단계'] == '관광지형')).sum())}곳 포함)",
          f"- 기능군이 하나뿐인 시장(2위 LQ = 0) {single}곳은 `LQ_1위÷2위`를 빈칸으로 둠", "",
          "## 2. 관광 근거 분포", "",
          "| 근거 종류 수 | 시장 수 |", "|---|---|"]
    L += [f"| {k}종 | {v} |" for k, v in r["관광_근거수"].value_counts().sort_index().items()]
    if tour_n is not None:
        L += ["", "| 근거 | 근거 있는 시장 | 그중 관광지형 |", "|---|---|---|"] + [
            f"| {k} | {v} | {tour_y[k]} |" for k, v in tour_n.items()]
        L += ["",
              "- 여러 표본으로 나뉜 우산형 시장은 시장 전체 근거를 구성 단위 모두에 적용했다(관광_근거.csv `비고` 열)."]
    L += ["", "## 3. LQ 기준 (관광지형을 뺀 시장의 업체 수 합)", "", "| 기능군 | 업종 | 기준집단 비중 |", "|---|---|---|"]
    L += [f"| {g} | {', '.join(GROUPS[g])} | {ref_share[g]:.3f} |" for g in GROUPS]
    L += ["", "유형별 자기 기능군 LQ 중앙값: " + " / ".join(
        f"{g} {x[x['2단계'] == g][f'LQ_{g}'].median():.2f}" for g in GROUPS)]
    if cross is not None:
        c = cross.reset_index().rename(columns={"1단계": "1단계 \\ 2단계"})
        L += ["", "## 4. 1단계 × 2단계 교차표", "", md_table(c), "",
              "- 판정 보류는 2단계 유형만 붙이고 표 본문과 따로 본다.",
              "- 칸별 대표 시장(업체 수 큰 순 3곳)은 엑셀 `칸별 대표 시장` 시트에 있다."]
    L += ["", "## 5. 해석할 때 주의", "",
          "- 관광지형은 '해외 노출' 기준이다. 국내 관광객이 많아도 영문 자료가 없으면 빠진다.",
          "- 영문 이름이 겹치는 시장(○○중앙시장, 평화시장 등)은 오매칭 가능성이 있다. 대표 시장은 근거 URL을 열어 확인한다.",
          f"- 업종 자료는 시장 안 상가업소 기준이다. 업체 {LOW_N}곳 미만 시장은 한두 곳에 따라 유형이 바뀔 수 있다.",
          "- 관광지형도 `LQ_기능군` 열에 업종 특화 기능을 적어 두었다. 관광지형 안에서 전략을 나눌 때 쓴다."]
    (out_dir / "2단계_보고서.md").write_text("\n".join(L) + "\n", encoding="utf-8")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True, help="통합데이터 (.xlsx/.csv)")
    ap.add_argument("--tourism", required=True, help="관광_근거.csv")
    ap.add_argument("--stage1", help="1단계_분류결과.xlsx (있으면 교차표 생성)")
    ap.add_argument("--output", required=True)
    a = ap.parse_args()
    out_dir = Path(a.output)
    out_dir.mkdir(parents=True, exist_ok=True)

    d, tour, s1 = load(a)
    r, ref_share = classify(d, tour)
    cross = reps = None
    if s1 is not None:
        r = r.merge(s1, on="market_code", how="left")
        r["시장유형"] = r["1단계"].fillna("1단계 없음") + " × " + r["2단계"]
        cross, reps = cross_tables(r)
    r["_a"] = r["2단계"].map({k: i for i, k in enumerate(T_ORDER)})
    r = r.sort_values(["_a", "sido", "market_name"]).drop(columns="_a")
    ref_tbl = pd.DataFrame({"기능군": list(GROUPS), "업종": [", ".join(v) for v in GROUPS.values()],
                            "기준집단 비중": ref_share.round(4).to_numpy()})

    raw_t = pd.read_csv(a.tourism, encoding="utf-8-sig")
    ev_cols = [c for c in EVID if c in raw_t.columns]
    tour_n = raw_t[ev_cols].notna().sum() if ev_cols else None
    tour_y = raw_t[raw_t[ev_cols].notna().sum(axis=1) >= TOUR_MIN][ev_cols].notna().sum() if ev_cols else None

    from openpyxl.styles import Font
    from openpyxl.utils import get_column_letter
    with pd.ExcelWriter(out_dir / "2단계_분류결과.xlsx", engine="openpyxl") as w:
        r.to_excel(w, index=False, sheet_name="시장별 결과")
        if cross is not None:
            cross.reset_index().rename(columns={"1단계": "1단계 \\ 2단계"}).to_excel(w, index=False, sheet_name="교차표")
            reps.to_excel(w, index=False, sheet_name="칸별 대표 시장")
        ref_tbl.to_excel(w, index=False, sheet_name="LQ 기준")
        for ws in w.sheets.values():
            for c in ws[1]:
                c.font = Font(bold=True)
            for i, c in enumerate(ws[1], 1):
                ws.column_dimensions[get_column_letter(i)].width = max(10, min(40, len(str(c.value)) * 2))
            ws.freeze_panes = "C2" if ws.title == "시장별 결과" else "B2"
            ws.auto_filter.ref = ws.dimensions
    report(r, ref_share, cross, tour_n, tour_y, out_dir)

    print(r["2단계"].value_counts().to_string())
    print("부유형 병기", (r["부유형"] != "").sum(), "/ 신뢰도 낮음", r["신뢰도"].str.startswith("낮음").sum())
    print(ref_tbl.to_string(index=False))
    if cross is not None:
        print(cross.to_string())


if __name__ == "__main__":
    main()
