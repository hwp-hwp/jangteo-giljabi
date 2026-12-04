"""전통시장 통합 데이터셋 생성기 (market-dataset-builder 스킬용)

사용법
  python build_dataset.py --input <원자료 폴더> [--input <폴더2> ...] --output <저장 폴더>
                          [--end-year 2027] [--window 7] [--min-stores 30] [--min-obs 4]

원자료 폴더에서 파일 이름 키워드로 5종 자료를 찾는다(같은 종류가 여러 개면 파일명의 날짜가 가장 늦은 것).
  master  : '전통시장현황'                    (시장코드·시장명·주소·시설 보유 여부)
  std     : '전통시장표준데이터'               (위도·경도)
  emp     : '점포수' + '종사자'                (시장면적 → 시장 반경)
  yearly  : '연도별' + '빈점포' (zip 또는 폴더) (연도별 영업점포·빈점포, 파일명에 '(YYYY년)')
  stores  : '상가(상권)정보' zip               (업체 좌표·업종)
분석 기간: 기준연도 E(연도별 자료의 마지막 해, --end-year로 지정 가능)에서 window년 (기본 E-6 ~ E)
출력: 전통시장_통합데이터_E.xlsx / .csv, 구축리포트_E.md
"""
import argparse
import io
import re
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.neighbors import BallTree

sys.stdout.reconfigure(encoding="utf-8")
R_EARTH = 6_371_000
SUR_R = 500
LOG = []


def log(*a):
    s = " ".join(str(x) for x in a)
    print(s, flush=True)
    LOG.append(s)


# ======================================================================================
# 1. 공통: 이름·주소 정규화
# ======================================================================================
SIDO = {
    "서울": "서울", "부산": "부산", "부사": "부산", "대구": "대구", "인천": "인천", "광주": "광주",
    "대전": "대전", "울산": "울산", "세종": "세종", "경기": "경기", "강원": "강원",
    "충청북": "충북", "충북": "충북", "충청남": "충남", "충남": "충남",
    "전라북": "전북", "전북": "전북", "전라남": "전남", "전남": "전남",
    "경상북": "경북", "경북": "경북", "경상남": "경남", "경남": "경남", "제주": "제주",
}
CORP = r"(㈜|\(주\)|주\)|\(유\)|유\)|\(사\)|^주\s)"
GENERIC = {"시", "읍", "동", "면", "전통", "재래", "종합", "상가", "시장", "상설", "주변"}


def norm_sido(tok):
    tok = str(tok)
    for k in sorted(SIDO, key=len, reverse=True):
        if tok.startswith(k):
            return SIDO[k]
    return None


def sido_eq(a, b):
    """광주·전남은 2026년부터 '전남광주통합특별시' 표기가 섞여 있어 같은 권역으로 본다."""
    g = {"광주", "전남"}
    return a == b or (a in g and b in g)


def norm_name(s):
    s = re.sub(CORP, "", str(s))
    s = re.sub(r"[\s·\.\-_,!]", "", s)
    s = s.replace("오일", "5일").replace("센타", "센터").replace("부산광역시", "부산시")
    s = re.sub(r"5일장$", "5일시장", s)
    return s


def core_name(s):
    s = re.sub(r"\(.*?\)|\[.*?\]", "", str(s))
    s = norm_name(s)
    s = re.sub(r"(전통|재래|종합|골목|상설)", "", s)
    return re.sub(r"(시장|상가|상점가|마켓)$", "", s)


def alt_names(s):
    s = str(s)
    out = {norm_name(re.sub(r"\(.*?\)", "", s))}
    for inner in re.findall(r"\((.*?)\)", s):
        inner = re.sub(r"^(구|舊)[\s,\.]*", "", inner.strip())
        if len(inner) >= 2:
            out.add(norm_name(inner))
    return {x for x in out if x}


def norm_addr(a):
    toks = str(a).split()
    if toks and norm_sido(toks[0]) is not None:
        toks = toks[1:]
    return "".join(toks)


def addr_key(addr):
    """도로명(또는 동·리) + 번지만 키로 쓴다. 시도·시군구·읍면 표기 차이와 오타(합첩군 등)는 키에 넣지 않는다.
    예) '강원특별자치도 평창군 대화면 대화시장 2길 41' = '강원 평창군 대화면 대화시장2길 41' → R:대화시장2길41"""
    a = re.sub(r"(번지|일대|외\s*\d*\s*필지|일원)", "", str(addr)).replace("_", "-").replace("·", ".")
    a = re.sub(r"(\S)\s+(\d+(?:번)?(?:길|로))(?=[\s\d]|$)", r"\1\2", a)   # '대화시장 2길' → '대화시장2길'
    m = re.search(r"(?:^|\s)([가-힣0-9][가-힣0-9.]*(?:로|길)(?:\d+(?:번길|길))?)\s*(\d+(?:-\d+)?)", a)   # 3.15대로 등
    if m:
        return "R:" + m.group(1) + m.group(2)
    m = re.search(r"(?:^|\s)([가-힣0-9]+(?:동|리|가))\s*(\d+(?:-\d+)?)", a)
    return "J:" + m.group(1) + m.group(2) if m else None


def share2(a, b):
    return any(a[i:i + 2] in b for i in range(len(a) - 1))


def safe_fuzzy(a, b, sgg, sido):
    """지역 접두어·일반어만 다른 이름만 같은 시장으로 인정 (중앙↔신중앙, 4지구↔5지구 오매칭 방지)."""
    if re.findall(r"\d+", a) != re.findall(r"\d+", b):
        return False
    short, long_ = sorted([a, b], key=len)
    if short not in long_:
        return False
    extra = long_.replace(short, "", 1)
    region = {str(sgg)[:-1] if sgg else "", str(sgg) if sgg else "", str(sido)}
    for tok in sorted(region | GENERIC, key=len, reverse=True):
        if tok:
            extra = extra.replace(tok, "")
    return extra == ""


# ======================================================================================
# 2. 14업종 분류 (상가정보 상권업종 중·소분류 → C01~C14)
# ======================================================================================
IND14 = ["C01_농산물", "C02_수산건어물", "C03_정육축산", "C04_반찬떡가공", "C05_한식음식점", "C06_분식간편식",
         "C07_치킨피자외식", "C08_카페베이커리", "C09_주점", "C10_의류신발잡화", "C11_생활용품가전",
         "C12_미용화장품", "C13_의료약국안경", "C14_슈퍼편의점"]


def industry14(mid, small):
    m, s = str(mid), str(small)
    if s in ("채소/과일 소매업", "곡물/곡분 소매업"):
        return "C01_농산물"
    if s in ("수산물 소매업", "건어물/젓갈 소매업"):
        return "C02_수산건어물"
    if s == "정육점":
        return "C03_정육축산"
    if s in ("반찬/식료품 소매업", "떡/한과", "건강보조식품 소매업"):
        return "C04_반찬떡가공"
    if m == "한식":
        return "C05_한식음식점"
    if s in ("김밥/만두/분식", "토스트/샌드위치/샐러드", "그 외 기타 간이 음식점"):
        return "C06_분식간편식"
    if s in ("치킨", "피자", "버거") or m in ("중식", "일식", "서양식", "동남아시아", "기타 외국", "구내식당·뷔페"):
        return "C07_치킨피자외식"
    if m == "비알코올" or s in ("빵/도넛", "아이스크림/빙수"):
        return "C08_카페베이커리"
    if m == "주점":
        return "C09_주점"
    if m in ("섬유·의복·신발 소매", "시계·귀금속 소매"):
        return "C10_의류신발잡화"
    if m in ("가구 소매", "가전·통신 소매", "기타 생활용품 소매", "철물·건설자재 소매", "장식품 소매",
             "오락용품 소매", "중고 상품 소매", "식물 소매", "애완동물·용품 소매", "기타 상품 소매",
             "가전제품 수리", "기타 가정용품 수리", "가정용품 대여") or s == "가축 사료 소매업":
        return "C11_생활용품가전"
    if m in ("이용·미용", "욕탕·신체관리") or s == "화장품 소매업":
        return "C12_미용화장품"
    if s in ("약국", "의료기기 소매업") or m in ("안경·정밀기기 소매", "의원", "병원", "기타 보건"):
        return "C13_의료약국안경"
    if m in ("종합 소매", "음료 소매", "담배 소매") or s == "아이스크림 할인점":
        return "C14_슈퍼편의점"
    return "C99_기타"


# ======================================================================================
# 3. 파일 찾기·읽기
# ======================================================================================
RULES = {
    "master": lambda n: "전통시장현황" in n and "표준" not in n,
    "std": lambda n: "전통시장표준데이터" in n,
    "emp": lambda n: "점포수" in n and "종사자" in n,
    "yearly": lambda n: "연도별" in n and "빈점포" in n,
    "stores": lambda n: "상가" in n and "상권" in n and n.endswith(".zip"),
}


def file_date(p):
    d = re.findall(r"(20\d{6})", p.name)
    return d[-1] if d else "0"


def find_inputs(dirs):
    cands = {k: [] for k in RULES}
    for d in dirs:
        for p in Path(d).rglob("*"):
            if any(part.startswith(".") for part in p.parts):
                continue
            n = p.name
            for k, rule in RULES.items():
                if rule(n) and (p.suffix.lower() in (".csv", ".zip") or (k == "yearly" and p.is_dir())):
                    cands[k].append(p)
    found = {}
    for k, ps in cands.items():
        if not ps:
            raise SystemExit(f"[오류] '{k}' 자료를 찾지 못했습니다. 파일 이름 키워드는 REFERENCE.md 1절 참고.")
        if k == "yearly":  # zip을 폴더보다 우선, 그다음 날짜
            ps = sorted(ps, key=lambda p: (p.suffix.lower() == ".zip", file_date(p)))
        else:
            ps = sorted(ps, key=file_date)
        found[k] = ps[-1]
    return found


def read_csv_any(src, **kw):
    raw = src.read() if hasattr(src, "read") else Path(src).read_bytes()
    for enc in ("utf-8-sig", "cp949"):
        try:
            return pd.read_csv(io.BytesIO(raw), encoding=enc, low_memory=False, **kw)
        except UnicodeDecodeError:
            continue
    raise ValueError(f"인코딩을 알 수 없음: {src}")


def zip_name(info):
    if info.flag_bits & 0x800:
        return info.filename
    try:
        return info.filename.encode("cp437").decode("cp949")
    except UnicodeError:
        return info.filename


def col(df, *keys):
    for c in df.columns:
        if all(k in str(c) for k in keys):
            return c
    raise KeyError(f"열을 찾지 못함: {keys} / 실제 열: {list(df.columns)}")


# ======================================================================================
# 4. 단계별 처리
# ======================================================================================
def load_master(p):
    m = read_csv_any(p)
    m = m.rename(columns={"시장코드": "market_code", "시장명": "market_name", "시도": "sido", "시군구": "sgg",
                          "도로명주소": "road_addr", "지번주소": "jibun_addr"})
    m["sido"] = m["sido"].map(norm_sido)
    m.loc[m["sido"] == "세종", "sgg"] = "세종시"
    fac = [c for c in m.columns if str(c).replace(" ", "").endswith("여부")]
    m["facility_score"] = (m[fac] == "Y").mean(axis=1).round(3)
    m["has_parking"] = (m[col(m, "주차장")] == "Y").astype(int)
    m["k"] = m["market_name"].map(norm_name)
    m["ra"] = m["road_addr"].map(norm_addr)
    m["ja"] = m["jibun_addr"].map(norm_addr)
    log(f"- 기준 시장(전통시장현황): {len(m):,}곳, 시설 항목 {len(fac)}개")
    return m


def attach_std(m, p):
    s = read_csv_any(p)
    road, jibun = col(s, "도로명주소"), col(s, "지번주소")
    s["sido"] = s[road].fillna(s[jibun]).astype(str).str.split().str[0].map(norm_sido)
    s["k"] = s[col(s, "시장명")].map(norm_name)
    s["ra"], s["ja"] = s[road].map(norm_addr), s[jibun].map(norm_addr)
    lat, lon = [], []
    for _, r in m.iterrows():
        same = s["sido"].map(lambda x: sido_eq(x, r["sido"]))
        c = s[(s["k"] == r["k"]) & same]
        if len(c) != 1:
            c = c[(c["ra"] == r["ra"]) | (c["ja"] == r["ja"])] if len(c) > 1 else s[(s["ra"] == r["ra"]) & same]
        ok = len(c) == 1
        lat.append(c.iloc[0][col(s, "위도")] if ok else np.nan)
        lon.append(c.iloc[0][col(s, "경도")] if ok else np.nan)
    m["lat"], m["lon"] = pd.to_numeric(lat, errors="coerce"), pd.to_numeric(lon, errors="coerce")
    log(f"- 표준데이터 좌표 결합: {m['lat'].notna().sum():,}곳")
    return m


def attach_area(m, p):
    e = read_csv_any(p)
    e["sido"] = e[col(e, "지자체")].map(norm_sido)
    e["sgg_e"] = e[col(e, "지자체")].astype(str).str[2:]
    e["k"] = e[col(e, "상점가")].map(norm_name)
    e["area"] = pd.to_numeric(e[col(e, "면적")], errors="coerce")
    area = []
    for _, r in m.iterrows():
        c = e[(e["sido"] == r["sido"]) & e["k"].isin(alt_names(r["market_name"]) | {r["k"]})]
        if len(c) > 1:
            c = c[c["sgg_e"].str.startswith(str(r["sgg"])[:2])]
        area.append(c.iloc[0]["area"] if len(c) == 1 else np.nan)
    m["area_m2"] = area
    log(f"- 점포수·종사자 파일 면적 결합: {m['area_m2'].notna().sum():,}곳 ({p.name})")
    return m


def load_yearly(p):
    files = []
    if p.is_dir():
        for f in sorted(p.glob("*.csv")):
            files.append((f.name, f.read_bytes()))
    else:
        z = zipfile.ZipFile(p)
        for info in z.infolist():
            n = zip_name(info)
            if n.lower().endswith(".csv"):
                files.append((Path(n).name, z.read(info)))
    ys = {}
    for n, raw in files:
        y = re.findall(r"\((\d{4})년\)", n) or re.findall(r"(20\d{2})", n)
        if not y:
            continue
        d = read_csv_any(io.BytesIO(raw))
        d = d.iloc[:, :4]
        d.columns = ["name", "addr", "open", "empty"]
        for c in ("open", "empty"):
            d[c] = pd.to_numeric(d[c].astype(str).str.replace(",", "").str.strip(), errors="coerce")
        ys[int(y[0])] = d
    return ys


HERE = Path(__file__).resolve().parent


def load_alias(path=None):
    """시장_별칭.csv: 연도별 자료에 다른 이름으로 실린 시장 (market_code, 연도별_자료_이름, 비고). 이름 → [시장코드]"""
    p = Path(path) if path else HERE / "시장_별칭.csv"
    if not p.exists():
        return {}
    a = pd.read_csv(p, encoding="utf-8-sig", dtype=str).dropna(subset=["market_code", "연도별_자료_이름"])
    out = {}
    for r in a.itertuples():
        out.setdefault(norm_name(r.연도별_자료_이름), set()).add(r.market_code.strip())
    return out


def load_absent(path=None):
    """원자료_없음.csv: 연도별 자료 어느 해에도 없음을 확인한 시장 (market_code, 시장명, 사유)"""
    p = Path(path) if path else HERE / "원자료_없음.csv"
    if not p.exists():
        return pd.DataFrame(columns=["market_code", "시장명", "사유"])
    return pd.read_csv(p, encoding="utf-8-sig", dtype=str)


def match_yearly(m, ys, alias=None):
    alias = alias or {}
    mm = m.copy()
    mm["n"], mm["c"] = mm["market_name"].map(norm_name), mm["market_name"].map(core_name)
    mm["ak_road"], mm["ak_jibun"] = mm["road_addr"].map(addr_key), mm["jibun_addr"].map(addr_key)
    s2 = mm.groupby("sgg")["sido"].nunique()
    sgg2sido = mm[mm["sgg"].isin(s2[s2 == 1].index)].groupby("sgg")["sido"].first().to_dict()
    groups = {k: g for k, g in mm.groupby(["sido", "sgg"])}

    def split(addr):
        t = str(addr).split()
        if not t:
            return None, None
        sd = norm_sido(t[0])
        if sd is None:
            return sgg2sido.get(t[0]), t[0]
        return sd, ("세종시" if sd == "세종" else (t[1] if len(t) > 1 else None))

    code2sido = mm.set_index("market_code")["sido"].to_dict()
    rows, report, miss = [], [], []
    for y, d in sorted(ys.items()):
        sp = d["addr"].map(split)
        d = d.assign(sido=sp.str[0], sgg=sp.str[1], n=d["name"].map(norm_name), c=d["name"].map(core_name),
                     ak=d["addr"].map(addr_key))
        hit_n = 0
        for i, r in d.iterrows():
            g = groups.get((r["sido"], r["sgg"]))
            tiers = ["T1", "T2", "T3", "T4"]
            if g is None:
                g, tiers = mm[mm["sido"] == r["sido"]], ["T1", "T3"]
            hit, tier = None, None
            # T0 별칭표: 이름이 별칭과 같고 시도가 맞으면(시도를 못 읽으면 후보가 하나일 때만) 바로 연결
            al = [c for c in alias.get(r["n"], ()) if c in code2sido]
            al = [c for c in al if r["sido"] is None or sido_eq(code2sido[c], r["sido"])]
            if len(al) == 1:
                hit, tier = al[0], "T0"
                tiers = []
            for t in tiers:
                if t == "T1":
                    c = g[g["n"] == r["n"]]
                elif t == "T2":
                    c = g[(g["c"] == r["c"]) & (r["c"] != "")]
                elif t == "T3":
                    c = g[(g["ak_road"] == r["ak"]) | (g["ak_jibun"] == r["ak"])] if r["ak"] else g.iloc[0:0]
                    c = c[c["c"].map(lambda x: share2(x, r["c"]))]
                else:
                    c = g.loc[[j for j, x in g["n"].items() if safe_fuzzy(x, r["n"], r["sgg"], r["sido"])]]
                if len(c) == 1:
                    hit, tier = c.iloc[0]["market_code"], t
                    break
            if hit is not None:
                hit_n += 1
                rows.append((y, i, hit, int(tier[1]), r["open"], r["empty"]))
            else:
                miss.append((y, r["name"], r["addr"], r["sido"], r["sgg"], r["c"], r["open"], r["empty"]))
        report.append((y, len(d), hit_n))
    p = pd.DataFrame(rows, columns=["year", "row", "market_code", "tier", "open", "empty"])
    p = p.sort_values(["year", "market_code", "tier", "row"]).drop_duplicates(["year", "market_code"])
    p = p.dropna(subset=["open"])
    p["total"] = p["open"] + p["empty"]
    rep = pd.DataFrame(report, columns=["year", "rows", "matched"])
    rep["rate"] = (rep["matched"] / rep["rows"]).round(3)
    miss = pd.DataFrame(miss, columns=["year", "name", "addr", "sido", "sgg", "c", "open", "empty"])
    return p[["market_code", "year", "open", "empty", "total"]], rep, miss


def unmatched_report(m, panel, miss, absent, min_stores):
    """분석 기간 중 연도별 자료와 연결되지 않은 해가 있는 시장마다, 그 빠진 해의 연결 안 된 자료에서 후보를 찾는다.
    후보 = 같은 시도, 같은 시군구(또는 주소에 시군구 이름), 핵심어 두 글자 이상 겹침, 총점포 min_stores 이상.
    반환: (후보 표, 한 번도 연결되지 않았고 후보도 없는 시장)"""
    yy = lambda s: ",".join(str(x)[2:] for x in sorted(s))
    years = set(panel["year"]) | set(miss["year"])
    got = panel.groupby("market_code")["year"].apply(set).to_dict()
    mm = m[~m["market_code"].isin(set(absent["market_code"]))].copy()
    mm["c"] = mm["market_name"].map(core_name)
    ms = miss.assign(total=miss["open"] + miss["empty"])
    ms = ms[(ms["total"] >= min_stores) & (ms["c"].str.len() >= 2)]
    out = []
    for r in mm.itertuples():
        have = got.get(r.market_code, set())
        if len(r.c) < 2 or have >= years:
            continue
        # 시군구는 연도별 자료 표기가 틀리는 경우(합첩군 등)가 있어, 주소에 시군구 이름이 들어 있어도 후보로 본다
        sg = str(r.sgg)[:2]
        c = ms[(ms["sido"] == r.sido) & ~ms["year"].isin(have)
               & ((ms["sgg"] == r.sgg) | ms["addr"].astype(str).str.contains(sg, regex=False))]
        c = c.loc[c["c"].map(lambda x: share2(r.c, x)).astype(bool)]
        for name, h in c.groupby("name"):
            out.append((r.market_code, r.market_name, str(r.road_addr), yy(have) or "없음",
                        name, str(h["addr"].iloc[-1]), yy(h["year"]), int(h["total"].max())))
    um = pd.DataFrame(out, columns=["market_code", "기준표 시장명", "기준표 주소", "연결된 해(yy)",
                                    "연도별 자료 후보 이름", "후보 주소", "후보가 나온 해(yy)", "최대 총점포"])
    none = mm[~mm["market_code"].isin(set(got)) & ~mm["market_code"].isin(set(um["market_code"]))]
    return um, none


def spike_mask(op):
    """앞뒤 해 모두와 40% 넘게 차이 나고 방향이 반대인 값 → True."""
    lg = np.log2(np.where(op > 0, op, np.nan))
    J = np.log2(1.4)
    sp = np.zeros_like(op, dtype=bool)
    for t in range(1, op.shape[1] - 1):
        d1, d2 = lg[:, t] - lg[:, t - 1], lg[:, t] - lg[:, t + 1]
        sp[:, t] = (np.abs(d1) > J) & (np.abs(d2) > J) & (np.sign(d1) == np.sign(d2))
    return sp


def assign_stores(m, p):
    m = m.copy()
    m["core"] = m["market_name"].map(core_name)
    m["k_full"] = m["market_name"].map(lambda s: norm_name(re.sub(r"\(.*?\)", "", str(s))))
    m["r_in"] = (np.sqrt(m["area_m2"] / np.pi) * 1.2).clip(50, 400).fillna(100)
    use = ["상권업종중분류명", "상권업종소분류명", "시도명", "도로명주소", "건물명", "경도", "위도"]
    z = zipfile.ZipFile(p)
    res = {}
    n_store = 0
    for info in z.infolist():
        if not zip_name(info).lower().endswith(".csv"):
            continue
        st = read_csv_any(z.open(info), usecols=use).dropna(subset=["경도", "위도"]).reset_index(drop=True)
        n_store += len(st)
        sidos = {norm_sido(x) for x in st["시도명"].dropna().unique()} - {None}
        mk = m[m["sido"].map(lambda x: any(sido_eq(x, s) for s in sidos))].copy()
        if mk.empty:
            continue
        st["ind14"] = [industry14(a, b) for a, b in zip(st["상권업종중분류명"], st["상권업종소분류명"])]
        st["ra"] = st["도로명주소"].map(norm_addr)
        st["bld"] = st["건물명"].fillna("").astype(str).str.replace(" ", "")
        miss = mk["lat"].isna()  # 좌표 없는 시장: 같은 도로명주소 업체 평균 좌표
        if miss.any():
            g = st.groupby("ra")[["위도", "경도"]].mean()
            mk.loc[miss, "lat"] = mk.loc[miss, "ra"].map(g["위도"])
            mk.loc[miss, "lon"] = mk.loc[miss, "ra"].map(g["경도"])
        mk = mk[mk["lat"].notna()].reset_index(drop=True)
        tree = BallTree(np.radians(st[["위도", "경도"]].to_numpy()), metric="haversine")
        idx, dist = tree.query_radius(np.radians(mk[["lat", "lon"]].to_numpy()), r=1000 / R_EARTH, return_distance=True)
        best, sur = {}, []
        ra_all, bld_all = st["ra"].to_numpy(), st["bld"].to_numpy().astype(str)
        for j in range(len(mk)):
            ii, dd = idx[j], dist[j] * R_EARTH
            row = mk.iloc[j]
            same_addr = ra_all[ii] == row["ra"]
            core = row["core"]
            pats = [q for q in {core + "시장", core + "상가", row["k_full"]} if len(core) >= 2 and len(q) >= 3]
            name_hit = np.zeros(len(ii), bool)
            for q in pats:
                name_hit |= np.char.find(bld_all[ii], q) >= 0
            r1, r2 = same_addr | name_hit, dd <= row["r_in"]
            for k in np.where(r1 | r2)[0]:
                cand = (0 if r1[k] else 1, dd[k] / row["r_in"], j)
                if ii[k] not in best or cand[:2] < best[ii[k]][:2]:
                    best[ii[k]] = cand
            sur.append(ii[dd <= SUR_R])
        in_of = {s: v[2] for s, v in best.items()}
        ind = st["ind14"].to_numpy()
        for j in range(len(mk)):
            in_idx = np.array([s for s, jj in in_of.items() if jj == j], dtype=int)
            sur_idx = np.array([s for s in sur[j] if in_of.get(s) != j], dtype=int)
            vin, vsur = pd.Series(ind[in_idx]).value_counts(), pd.Series(ind[sur_idx]).value_counts()
            r = {"lat_used": mk.at[j, "lat"], "lon_used": mk.at[j, "lon"]}
            for c in IND14:
                r[f"in_n_{c}"], r[f"sur_n_{c}"] = int(vin.get(c, 0)), int(vsur.get(c, 0))
            res[mk.at[j, "market_code"]] = r
        log(f"  · {zip_name(info).split('_')[-2] if '_' in zip_name(info) else zip_name(info)}: 업체 {len(st):,} / 시장 {len(mk)} / 시장 안 배정 {len(best):,}")
    out = pd.DataFrame.from_dict(res, orient="index")
    out.index.name = "market_code"
    log(f"- 상가정보 업체 {n_store:,}개 처리, 업종 집계 시장 {len(out):,}곳")
    return out.reset_index()



# ======================================================================================
# 5. 실행
# ======================================================================================
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", action="append", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--end-year", type=int)
    ap.add_argument("--window", type=int, default=7)
    ap.add_argument("--min-stores", type=int, default=30)
    ap.add_argument("--min-obs", type=int, default=4)
    ap.add_argument("--alias", help="시장_별칭.csv 경로 (기본: resources/시장_별칭.csv)")
    ap.add_argument("--absent", help="원자료_없음.csv 경로 (기본: resources/원자료_없음.csv)")
    a = ap.parse_args()
    out = Path(a.output)
    out.mkdir(parents=True, exist_ok=True)

    f = find_inputs(a.input)
    log("## 사용한 원자료")
    for k, p in f.items():
        log(f"- {k}: {p.name}")
    log("\n## 처리 기록")
    m = load_master(f["master"])
    m = attach_std(m, f["std"])
    m = attach_area(m, f["emp"])

    ys = load_yearly(f["yearly"])
    E = a.end_year or max(ys)
    if E not in ys:
        raise SystemExit(f"[오류] 연도별 자료에 {E}년이 없습니다. 있는 연도: {sorted(ys)}")
    S = E - a.window + 1
    Y = list(range(S, E + 1))
    log(f"- 연도별 자료: {min(ys)}~{max(ys)}년 {len(ys)}개 파일 → 분석 기간 {S}~{E}년")
    alias = load_alias(a.alias)
    absent = load_absent(a.absent)
    log(f"- 별칭표: {sum(len(v) for v in alias.values())}개 이름 / 원자료 없음 확인: {len(absent)}곳")
    panel, rep, miss = match_yearly(m, {y: d for y, d in ys.items() if S <= y <= E}, alias)
    for r in rep.itertuples():
        log(f"  · {r.year}년 매칭 {r.matched:,}/{r.rows:,} ({r.rate:.1%})")
    um, none = unmatched_report(m, panel, miss, absent, a.min_stores)

    op = panel.pivot(index="market_code", columns="year", values="open").reindex(index=m["market_code"], columns=Y)
    tot = panel.pivot(index="market_code", columns="year", values="total").reindex(index=m["market_code"], columns=Y)
    rep_open = op[E].fillna(op[E - 1])
    rep_total = tot[E].fillna(tot[E - 1])
    sp = spike_mask(op.to_numpy(float))
    op_c = op.mask(sp)
    first = op_c[S].fillna(op_c[S + 1])
    last = op_c.ffill(axis=1).iloc[:, -1]
    obs = op.notna()
    log(f"- 스파이크(오기 추정) 결측 처리: {int(sp.sum())}개 관측")

    m = m.set_index("market_code")
    m["rep_total"], m["rep_open"] = rep_total, rep_open
    m["growth"] = last / first - 1
    m["keep"] = ((rep_total >= a.min_stores) & obs[[S, S + 1]].any(axis=1) & obs[[E - 1, E]].any(axis=1)
                 & (obs.sum(axis=1) >= a.min_obs))
    m = m.reset_index()
    log(f"- 표본: 총점포 {a.min_stores}개 이상 + {S}·{S+1} 중 1개, {E-1}·{E} 중 1개, {a.min_obs}시점 이상 관측 → "
        f"{int(m['keep'].sum()):,}곳 / {len(m):,}곳")

    st = assign_stores(m, f["stores"])  # 업체 배정은 전체 시장 기준(가까운 시장 경쟁)
    m = m[m["keep"]].merge(st, on="market_code", how="left")

    d = pd.DataFrame({
        "market_code": m["market_code"], "market_name": m["market_name"], "sido": m["sido"], "sigungu": m["sgg"],
        "road_addr": m["road_addr"], "lat": m["lat_used"], "lon": m["lon_used"],
        f"stores_{E}": m["rep_total"], f"open_stores_{E}": m["rep_open"],
        f"empty_stores_{E}": m["rep_total"] - m["rep_open"],
        f"vacancy_rate_{E}": (1 - m["rep_open"] / m["rep_total"]).round(3),
        f"open_growth_{S}_{E}": m["growth"].round(3),
    })
    # 연도별 영업점포·총점포 (원자료 값 그대로, 스파이크도 지우지 않음 → 시장 유형 분류 1단계 시계열용)
    for y in Y:
        d[f"open_{y}"] = m["market_code"].map(op[y]).to_numpy()
    for y in Y:
        d[f"total_{y}"] = m["market_code"].map(tot[y]).to_numpy()
    d["facility_score"], d["has_parking"] = m["facility_score"], m["has_parking"]
    for side in ("in", "sur"):
        n = m[[f"{side}_n_{c}" for c in IND14]]
        d[f"stores_{'in_market' if side == 'in' else 'within_500m'}"] = n.sum(axis=1)
    for side in ("in", "sur"):
        n = m[[f"{side}_n_{c}" for c in IND14]]
        tot14 = n.sum(axis=1).replace(0, np.nan)
        for c in IND14:
            d[f"{side}_{c}"] = (m[f"{side}_n_{c}"] / tot14).round(3)
    d = d.sort_values(["sido", "sigungu", "market_name"])

    base = f"전통시장_통합데이터_{E}"
    d.to_csv(out / f"{base}.csv", index=False, encoding="utf-8-sig")
    with pd.ExcelWriter(out / f"{base}.xlsx", engine="openpyxl") as w:
        d.to_excel(w, index=False, sheet_name="통합데이터")
        ws = w.sheets["통합데이터"]
        ws.freeze_panes = "C2"
        from openpyxl.styles import Font
        from openpyxl.utils import get_column_letter
        for c in ws[1]:
            c.font = Font(bold=True)
        for i, c in enumerate(d.columns, 1):
            ws.column_dimensions[get_column_letter(i)].width = max(10, min(28, len(c) * 1.3))
        ws.auto_filter.ref = ws.dimensions

    na = d.isna().sum()
    log("\n## 결과")
    log(f"- {base}.xlsx / .csv : {len(d):,}행 × {d.shape[1]}열")
    log(f"- 빈칸: 좌표 {na['lat']}곳, 시장 안 업종 {na['in_C01_농산물']}곳, 주변 업종 {na['sur_C01_농산물']}곳")
    log("\n## 연도별 자료에 연결되지 않은 시장 (확인 필요)")
    log(f"- 원자료 없음으로 확인된 시장 {len(absent)}곳은 제외: " + ", ".join(absent["시장명"].astype(str)))
    if len(um):
        log(f"- 같은 시군구에 이름이 비슷한 자료가 있는 시장 {um['market_code'].nunique()}곳. "
            "같은 시장이 맞으면 resources/시장_별칭.csv에 한 줄 추가 후 다시 실행한다.\n")
        log("| " + " | ".join(um.columns) + " |\n|" + "---|" * um.shape[1])
        for r in um.itertuples(index=False):
            log("| " + " | ".join(str(x) for x in r) + " |")
    else:
        log("- 후보가 있는 미연결 시장 없음")
    # 사용자 확인용 별칭 후보표: 같은_시장 열에 Y로 적은 행만 시장_별칭.csv로 옮긴다
    um.assign(같은_시장="", 비고="").to_csv(out / f"별칭_후보_{E}.csv", index=False, encoding="utf-8-sig")
    if len(none):
        log(f"- 비슷한 이름의 후보도 없는 시장 {len(none)}곳 (폐업·통합 또는 이름이 완전히 바뀐 경우. 필요하면 주소로 찾아 별칭표에 넣는다): "
            + ", ".join(none["market_name"].astype(str)))
    (out / f"구축리포트_{E}.md").write_text(f"# 전통시장 통합 데이터 구축 리포트 ({E}년 기준)\n\n" + "\n".join(LOG), encoding="utf-8")


if __name__ == "__main__":
    main()
