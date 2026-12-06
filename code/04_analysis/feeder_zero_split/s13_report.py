"""교수님 피드백(연계버스 0건) 대응 분석을 한 번에 다시 계산해 md로 정리
- 회귀: OLS + HC3 (statsmodels 없이 numpy로 계산, 기존 표 13·14와 동일하게 재현됨)
- 노선 유무: 노선도(GBIS) 기준 = S13_격자별_노선유무_카드vsGBIS.csv 의 노선_GBIS_ID
- 맨–휘트니: 단측(이용 집단이 더 많이 감소), 연속성 보정 정규근사, U = 이용 집단이 더 많이 줄었거나 덜 늘어난 쌍의 수(동점 0.5)
"""
import re, sys
from pathlib import Path
import numpy as np, pandas as pd
from scipy import stats
from scipy.stats import mannwhitneyu
sys.stdout.reconfigure(encoding="utf-8")
HERE = Path(__file__).resolve().parent; K = HERE.parents[1]
MD = K / "논문작성중" / "교수님피드백_연계버스0건_분석정리.md"

def ols_hc3(y, X):
    X = np.column_stack([np.ones(len(y)), X]); y = np.asarray(y, float)
    XtXi = np.linalg.inv(X.T @ X); b = XtXi @ X.T @ y; e = y - X @ b
    h = np.einsum("ij,jk,ik->i", X, XtXi, X)
    V = XtXi @ (X.T * (e / (1 - h)) ** 2) @ X @ XtXi
    se = np.sqrt(np.diag(V)); n, k = X.shape
    p = 2 * stats.norm.sf(np.abs(b / se))
    r2 = 1 - (e @ e) / ((y - y.mean()) @ (y - y.mean())); r2a = 1 - (1 - r2) * (n - 1) / (n - k)
    R = np.eye(k)[1:]; F = (R @ b) @ np.linalg.inv(R @ V @ R.T) @ (R @ b) / (k - 1)
    return b[1:], p[1:], r2, r2a, F, stats.f.sf(F, k - 1, n - k), n

# ---------- 자료 ----------
d = pd.read_csv(K / "건수기준_재분석/10_가설검증/tables/H11a_격자별_공급구조_GTX역행.csv", encoding="utf-8-sig").set_index("셀 ID")
d["노선"] = pd.read_csv(HERE / "S13_격자별_노선유무_카드vsGBIS.csv", encoding="utf-8-sig").set_index("셀 ID")["노선_GBIS_ID"].reindex(d.index)
cells = pd.read_csv(next((K / "data/processed").glob("16_*")), dtype=str)
s2c = {x.lstrip("0"): int(c) for c, s in zip(cells["셀 ID"], cells["2024년 정류장 ID"].fillna("")) for x in re.findall(r"\d{6,}", s)}
t = pd.read_csv(K / "gtx_a_seoul_bus_outputs/transport_card/gtx_a_transport_card_20241017_raw_with_coords_api_filled.csv", dtype=str)
t["cell"] = t["승차정류장ID"].astype(str).str.replace(".0", "", regex=False).str.lstrip("0").map(s2c)
t = t[t.cell.notna()].copy(); t["cell"] = t.cell.astype(int); t["hour"] = t.ride_dt.str[8:10].astype(int)
rd = pd.to_datetime(t.ride_dt, format="%Y%m%d%H%M%S"); gd = pd.to_datetime(t.goff_dt, format="%Y%m%d%H%M%S", errors="coerce")
t["tt"] = (gd - rd).dt.total_seconds() / 60
def hv(a1, o1, a2, o2):
    a1, o1, a2, o2 = map(np.radians, (a1, o1, a2, o2))
    a = np.sin((a2-a1)/2)**2 + np.cos(a1)*np.cos(a2)*np.sin((o2-o1)/2)**2
    return 6371000*2*np.arcsin(np.sqrt(a))
la, lo = pd.to_numeric(t["하차위도"], errors="coerce"), pd.to_numeric(t["하차경도"], errors="coerce")
t["has"] = la.notna() & lo.notna()
t["comp"] = (hv(la, lo, 37.5547, 126.9707) <= 1000) | (hv(la, lo, 37.619001, 126.921008) <= 1000)
pk = t[t.hour.between(6, 9)]
d["경쟁 출근"] = pk[pk.has].groupby("cell").comp.mean() * 100
d["통행시간 출근"] = pk[(pk.tt > 0) & (pk.tt <= 240)].groupby("cell").tt.mean()

base = ["log(1+GTX역 보행시간)", "IC 도로거리(km)", "경쟁", "통행", "20~50대 인구(명)", "log(1+건축물 연면적)", "주거지역 비율(%)"]
LBL = {"log(1+GTX역 보행시간)": "GTX역까지 도보시간", "IC 도로거리(km)": "IC까지 거리", "경쟁": "GTX·광역버스 목적지 중첩 비율",
       "통행": "평균 버스 통행시간", "20~50대 인구(명)": "20~50대 인구", "log(1+건축물 연면적)": "건축물 연면적", "주거지역 비율(%)": "주거지역 비율",
       "탐": "연계버스 탄 곳 더미", "노선": "노선 있음 더미", "안탐": "노선 있는데 안 탄 곳 더미"}
spec = {"일일": ("Δ광역", "GTX 경쟁 목적지 비율(%)", "평균 버스 통행시간(분)", "GTX역행 2025"),
        "출근시간대": ("Δ광역 출근", "경쟁 출근", "통행시간 출근", "GTX역행 2025 출근")}
data = {}
for nm, (Y, comp, tt, feed) in spec.items():
    x = d.rename(columns={comp: "경쟁", tt: "통행"}).copy()
    x["탐"] = (x[feed] > 0).astype(int); x["안탐"] = ((x["노선"] == 1) & (x["탐"] == 0)).astype(int); x["Y"] = x[Y]
    data[nm] = x

MODELS = [
    ("1", "기본 모형", "전체", []),
    ("2", "이용 더미 모형", "전체", ["탐"]),
    ("3", "노선 더미 모형", "전체", ["노선"]),
    ("4", "세 집단 더미 모형", "전체", ["안탐", "탐"]),
    ("5a", "노선 격자 기본 모형", "노선있음", []),
    ("5", "노선 격자 이용 더미 모형", "노선있음", ["탐"]),
]
G1, G2, G3 = "① 노선 없는 격자", "② 노선 있는 미이용 격자", "③ 노선 있는 이용 격자"
LBL2 = {"탐": "이용 격자 더미", "노선": "노선 있음 더미", "안탐": "② 노선 있는 미이용 격자 더미"}
def fmt_p(p): return "< .001" if p < 0.001 else f"{p:.3f}"
def fmt_b(b): return f"{b:.3f}".replace("-", "−")

res = {}
for nm, x in data.items():
    x = x.dropna(subset=base + ["Y"])
    for code, title, sample, extra in MODELS:
        xx = x if sample == "전체" else x[x["노선"] == 1]
        xs = base + extra
        b, p, r2, r2a, F, Fp, n = ols_hc3(xx["Y"].values, xx[xs].values)
        res[(nm, code)] = dict(zip(xs, zip(b, p)), _fit=(r2, r2a, F, Fp, n))

L = []
w = L.append
w("# 교수님 피드백 대응: 연계버스 0건 문제 분석 정리\n")
w("작성: 2026-12-06 · 자료와 변수는 논문 표 13·14와 같음 · 회귀는 OLS(HC3), 유의수준 0.05\n")
w("## 1. 교수님 피드백 (미팅 40~45분)\n")
w("- 126개 격자 중 연계버스 0건이 많다(일일 83개, 출근 88개). 0건 안에는 **연계버스가 아예 없는 곳**과 **있는데 안 탄 곳**이 섞여 있다.")
w("- 건수를 연속형으로 쓰면 0→1과 1→2를 같게 보게 되는데, 0건과 1건은 의미가 다르다. **더미를 넣거나 분리해서 보았다는 설명이 꼭 있어야 한다.**")
w("- 광역버스 OLS에 '연계버스 있음/없음' 더미를 하나 넣어 보고, **더미가 유의하고 R²가 조금이라도 오르면** 그것이 맨–휘트니보다 깔끔하다. 맨–휘트니는 심사자가 요청하면 추가.\n")

w("## 2. 격자 구분 기준\n")
w("**노선 유무는 노선도 기준**으로 정하였다.")
w("1. 경기도 버스정보(GBIS)에서 운정중앙역·킨텍스역·대곡역 이름이 들어간 정류장 17곳(미정차 제외)을 찾았다.")
w("2. 이 정류장을 지나는 노선 중 **마을버스 28개, 일반·좌석 시내버스 29개, 모두 57개 노선**을 골랐다(광역·직행·공항버스와 수요응답 버스는 제외).")
w("3. 각 노선의 경유 정류장을 받아 ARS 번호로 교통카드 정류장 ID에 연결하고, 격자 안 정류장 중 하나라도 해당하면 '노선 있음'으로 보았다.")
w("4. '이용 격자'는 2025-11-06 교통카드 기록에서 GTX역 연계버스 승차가 1건 이상인 격자, '미이용 격자'는 0건인 격자이다(논문과 같음).\n")
w("**집단 이름**\n")
w("| 기호 | 이름 | 뜻 |"); w("|---|---|---|")
w(f"| ① | 노선 없는 격자 | GTX역으로 가는 마을·시내버스 노선이 지나지 않는 격자 |")
w(f"| ② | 노선 있는 미이용 격자 | 노선은 지나지만 연계버스 이용기록이 없는 격자 |")
w(f"| ③ | 노선 있는 이용 격자 | 노선이 지나고 연계버스 이용기록이 있는 격자 |")
w("")
w("점검: 연계버스 이용이 있는데 '노선 없음'으로 분류된 격자는 1개(대곡, 1건)뿐이었다.\n")
w("> 처음에는 교통카드 기록에 승하차가 찍힌 정류장으로 노선 유무를 정했으나, 이용이 없는 정류장을 '노선 없음'으로 잘못 잡아(노선 없음 57개) 버렸다. 노선도 기준으로는 노선 없음 29개이다.\n")
for nm, x in data.items():
    x = x.copy(); x["집단"] = np.where(x["노선"] == 0, G1, np.where(x["탐"] == 0, G2, G3))
    ct = pd.crosstab(x["집단"], x["권역"], margins=True, margins_name="합계")
    w(f"**{nm} 격자 수**\n")
    w("| 집단 | " + " | ".join(ct.columns) + " |"); w("|---|" + "---|" * len(ct.columns))
    for i, r in ct.iterrows(): w(f"| {i} | " + " | ".join(str(v) for v in r.values) + " |")
    w("")
w("※ 일일 '① 노선 없는 격자' 중 1개(대곡)는 이용 1건이 있어, 회귀의 '이용 더미'에는 1로 들어간다.\n")

w("## 3. 광역버스 회귀 (종속변수: 광역버스 승차 변화량 ΔB)\n")
w("| 번호 | 모형 이름 | 한 줄 설명 | 사용한 격자 (일일 / 출근) |"); w("|---|---|---|---|")
desc = {"1": "지금 논문 표 13·14", "2": "기본 모형 + 연계버스 이용 여부 더미 (③ vs ①+②)", "3": "기본 모형 + 연계버스 노선 유무 더미 (②+③ vs ①)",
        "4": "노선 없는 격자를 기준으로 ②, ③ 더미 2개 추가", "5a": "노선 있는 격자만 남긴 기본 모형 (5번 비교용)",
        "5": "노선 있는 격자만 남겨 이용 여부 더미 추가 (③ vs ②, **맨–휘트니 노선 격자 비교와 같은 비교**)"}
for code, title, sample, extra in MODELS:
    w(f"| {code} | {title} | {desc[code]} | {'126 / 113' if sample == '전체' else '97 / 92'} |")
w("")
for nm in data:
    w(f"### 3.{1 if nm == '일일' else 2} {nm}\n")
    cols = [m[0] for m in MODELS]
    w("| 독립변수 | " + " | ".join(f"{c}. {t} 계수 | p" for c, t, _, _ in MODELS) + " |")
    w("|---|" + "---:|---:|" * len(cols))
    for v in base + ["노선", "안탐", "탐"]:
        cells_ = []
        for c in cols:
            r = res[(nm, c)]
            cells_ += [fmt_b(r[v][0]), fmt_p(r[v][1])] if v in r else ["", ""]
        w(f"| {LBL2.get(v, LBL[v])} | " + " | ".join(cells_) + " |")
    for lab, i, f in (("R²", 0, "{:.3f}"), ("수정된 R²", 1, "{:.3f}"), ("F", 2, "{:.3f}"), ("모형 p", 3, None), ("격자 수", 4, "{:.0f}")):
        cells_ = []
        for c in cols:
            v = res[(nm, c)]["_fit"][i]
            cells_ += [fmt_p(v) if f is None else f.format(v), ""]
        w(f"| {lab} | " + " | ".join(cells_) + " |")
    w("")
w("**회귀 요약**\n")
w("| 모형 | 일일 더미 계수 (p) | 출근 더미 계수 (p) |"); w("|---|---|---|")
for code, title, sample, extra in MODELS:
    if not extra: continue
    s = []
    for nm in data:
        s.append("<br>".join(f"{LBL2[e]} {fmt_b(res[(nm, code)][e][0])} ({fmt_p(res[(nm, code)][e][1])})" for e in extra))
    w(f"| {code}. {title} | {s[0]} | {s[1]} |")
w("")
w(f"- 어떤 방식으로 더미를 넣어도 **0.05 기준에서 유의한 더미는 없다.** 가장 가까운 것은 세 집단 더미 모형의 일일 이용 격자 더미(p = {fmt_p(res[('일일', '4')]['탐'][1])}, 노선 없는 격자와 비교).")
w("- 기본 모형에서 유의했던 변수(도보시간, 목적지 중첩 비율, 출근의 IC 거리·주거지역 비율)는 더미를 넣어도 대체로 유의성이 유지된다.")
w("- 노선 격자 모형(5a·5)은 격자 수가 달라(97·92개) 기본 모형과 R²를 직접 비교하지 않는다.\n")

w("## 4. 맨–휘트니 U 단측 검정 (종속: 광역버스 승차 변화량)\n")
w("| 이름 | 한 줄 설명 | 사용한 격자 |"); w("|---|---|---|")
w("| **노선 격자 비교** (새 기준) | 노선 있는 격자만 남겨 이용 격자 vs 미이용 격자 (③ vs ②) | 97 |")
w("| **전체 격자 비교** (지금 논문) | 이용 격자 vs 미이용 격자, 노선 없는 격자 포함 (③ vs ①+②) | 126 |")
w("| **노선 유무 비교** (참고) | 노선 있는 격자 vs 노선 없는 격자 (②+③ vs ①) | 126 |")
w("")
w("U는 두 집단에서 격자를 하나씩 뽑은 모든 쌍 중 이용 격자(노선 유무 비교에서는 노선 있는 격자)의 광역버스 승차가 더 많이 줄었거나 덜 늘어난 쌍의 수(같으면 0.5)이다. 쌍의 수에 가까울수록 그 집단에서 더 많이 줄었다는 뜻이다.\n")
def mw_rows(nm, x, grp_a, grp_b):
    out = []
    for g, xx in list(x.groupby("권역")) + [("전체", x)]:
        a, b = xx[grp_a(xx)]["Y"], xx[grp_b(xx)]["Y"]
        if len(a) == 0 or len(b) == 0:
            out.append(f"| {g} | {len(b)} | {len(a)} | | | | |"); continue
        r = mannwhitneyu(a, b, alternative="less", method="asymptotic", use_continuity=True)
        U = len(a) * len(b) - r.statistic
        out.append(f"| {g} | {b.median():g}건 ({len(b)}개) | {a.median():g}건 ({len(a)}개) | {len(a)*len(b)} | {U:g} | {r.pvalue:.4f} |")
    return out
for title, ga, gb, note in (
    ("4.1 노선 격자 비교 (새 기준)", lambda z: (z["노선"] == 1) & (z["탐"] == 1), lambda z: (z["노선"] == 1) & (z["탐"] == 0), "③ 노선 있는 이용 격자 vs ② 노선 있는 미이용 격자, 노선 없는 격자는 제외"),
    ("4.2 전체 격자 비교 (지금 논문 표 18·19)", lambda z: z["탐"] == 1, lambda z: z["탐"] == 0, "이용 격자 vs 미이용 격자, 노선 없는 격자 포함 · 논문 값과 같은지 확인용"),
    ("4.3 노선 유무 비교 (참고)", lambda z: z["노선"] == 1, lambda z: z["노선"] == 0, "노선 있는 격자 vs 노선 없는 격자, 이용 여부와 관계없음")):
    w(f"### {title}\n"); w(f"({note})\n")
    for nm, x in data.items():
        a_lab, b_lab = ("노선 있는 격자", "노선 없는 격자") if title.startswith("4.3") else ("이용 격자", "미이용 격자")
        w(f"**{nm}**\n")
        w(f"| 권역 | {b_lab} 중앙값(격자 수) | {a_lab} 중앙값(격자 수) | 쌍의 수 | U | 단측 p |"); w("|---|---:|---:|---:|---:|---:|")
        for line in mw_rows(nm, x, ga, gb): w(line)
        w("")
w("**맨–휘트니 요약**\n")
w("- 노선 격자 비교로 바꿔도 **일일은 지금 논문(전체 격자 비교)과 결론이 같다**: 운정중앙·대곡 유의, 킨텍스 유의하지 않음.")
w("- 출근시간대는 운정중앙만 유의하고, 대곡은 같은 방향이지만 유의하지 않다(전체 격자 비교에서는 유의).\n")

w("## 5. 종합과 교수님께 여쭤볼 것\n")
w("| 같은 비교 (③ 노선 있는 이용 격자 vs ② 노선 있는 미이용 격자) | 일일 | 출근 |"); w("|---|---|---|")
for nm in data: pass
x1, x2 = data["일일"], data["출근시간대"]
def p_mw(x, g):
    xx = x[x["권역"] == g]; a = xx[(xx["노선"] == 1) & (xx["탐"] == 1)]["Y"]; b = xx[(xx["노선"] == 1) & (xx["탐"] == 0)]["Y"]
    return mannwhitneyu(a, b, alternative="less", method="asymptotic", use_continuity=True).pvalue
w("| 맨–휘트니 노선 격자 비교 (다른 조건 고려 안 함) | " + ", ".join(f"{g} {p_mw(x1, g):.3f}" for g in ("운정중앙", "대곡", "킨텍스")) + " | " + ", ".join(f"{g} {p_mw(x2, g):.3f}" for g in ("운정중앙", "대곡", "킨텍스")) + " |")
w(f"| 노선 격자 이용 더미 모형 (도보시간 등 함께 고려) | 이용 격자 더미 p = {fmt_p(res[('일일', '5')]['탐'][1])} | 이용 격자 더미 p = {fmt_p(res[('출근시간대', '5')]['탐'][1])} |")
w("")
w("1. 교수님 기준(더미가 유의하고 R² 상승)을 만족하는 회귀 모형은 없었다. → 회귀는 기본 모형(표 13·14) 그대로 두고, 맨–휘트니를 유지하는 것이 맞는지.")
w("2. 맨–휘트니를 **노선 격자 비교(4.1)**로 바꿀지, 전체 격자 비교(4.2)를 유지하고 4.1을 한두 문장으로 덧붙일지.")
w("3. 같은 비교를 회귀로 하면(노선 격자 이용 더미 모형) 차이가 유의하지 않다. 이 점을 논문에 적을지.\n")
w("## 6. 주의할 점\n")
w("- 노선도 자료는 받은 날(2026-12-06) 기준이라 2025-11-06 노선과 조금 다를 수 있다. 다만 그날 연계버스 이용이 있었던 격자는 1개(대곡, 1건)를 빼고 모두 노선 있는 격자로 확인되었다.")
w("- 회귀 p값은 HC3 표준오차에 정규분포를 적용하였다(기존 표 13·14와 같은 방식, 값도 일치).")
w("- 파일: `건수기준_재분석/13_노선도_GBIS/` (s13_gbis_supply.py: 노선도 받기·격자 연결, s13_report.py: 이 문서 생성)")
MD.write_text("\n".join(L) + "\n", encoding="utf-8")
print("저장:", MD)
print(res[("일일", "1")]["_fit"], res[("출근시간대", "1")]["_fit"])
