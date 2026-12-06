"""⑫ 광역버스 승차 변화 OLS(HC3)에 'GTX역 연계버스 이용 있음(1건 이상)' 더미를 넣어 기존 모형과 비교 (일일 126, 출근 113)
출근 변수(목적지 중첩 비율·평균 통행시간)는 2024-10-17 기록 중 06:00~09:59 승차로 다시 계산 (논문 표 14 재현 확인)
"""
import re
from pathlib import Path
import numpy as np, pandas as pd, statsmodels.api as sm

OUT = Path("건수기준_재분석/12_광역OLS_연계더미")
d = pd.read_csv("건수기준_재분석/10_가설검증/tables/H11a_격자별_공급구조_GTX역행.csv", encoding="utf-8-sig").set_index("셀 ID")
cells = pd.read_csv(next(Path("data/processed").glob("16_*")), dtype=str)
s2c = {x.lstrip("0"): int(c) for c, s in zip(cells["셀 ID"], cells["2024년 정류장 ID"].fillna("")) for x in re.findall(r"\d{6,}", s)}
t = pd.read_csv("gtx_a_seoul_bus_outputs/transport_card/gtx_a_transport_card_20241017_raw_with_coords_api_filled.csv", dtype=str)
t["cell"] = t["승차정류장ID"].astype(str).str.replace(".0", "", regex=False).str.lstrip("0").map(s2c)
t = t[t.cell.notna()].copy(); t["cell"] = t.cell.astype(int)
t["hour"] = t.ride_dt.str[8:10].astype(int)
rd = pd.to_datetime(t.ride_dt, format="%Y%m%d%H%M%S"); gd = pd.to_datetime(t.goff_dt, format="%Y%m%d%H%M%S", errors="coerce")
t["tt"] = (gd - rd).dt.total_seconds() / 60
def hv(lat1, lon1, lat2, lon2):
    lat1, lon1, lat2, lon2 = map(np.radians, (lat1, lon1, lat2, lon2))
    a = np.sin((lat2-lat1)/2)**2 + np.cos(lat1)*np.cos(lat2)*np.sin((lon2-lon1)/2)**2
    return 6371000*2*np.arcsin(np.sqrt(a))
la, lo = pd.to_numeric(t["하차위도"], errors="coerce"), pd.to_numeric(t["하차경도"], errors="coerce")
t["has"] = la.notna() & lo.notna()
t["comp"] = (hv(la, lo, 37.5547, 126.9707) <= 1000) | (hv(la, lo, 37.619001, 126.921008) <= 1000)
p = t[t.hour.between(6, 9)]
d["경쟁 출근"] = p[p.has].groupby("cell").comp.mean() * 100
d["통행시간 출근"] = p[(p.tt > 0) & (p.tt <= 240)].groupby("cell").tt.mean()

base = ["log(1+GTX역 보행시간)", "IC 도로거리(km)", "경쟁", "통행", "20~50대 인구(명)", "log(1+건축물 연면적)", "주거지역 비율(%)"]
spec = {"일일": ("Δ광역", "GTX 경쟁 목적지 비율(%)", "평균 버스 통행시간(분)", "GTX역행 2025"),
        "출근": ("Δ광역 출근", "경쟁 출근", "통행시간 출근", "GTX역행 2025 출근")}
rows = []
for nm, (Y, comp, tt, feed) in spec.items():
    x = d.rename(columns={comp: "경쟁", tt: "통행"}).copy()
    x["연계버스 이용 더미"] = (x[feed] > 0).astype(int)
    x = x.dropna(subset=base + [Y])
    for tag, xs in (("기존", base), ("+연계버스 이용 더미", base + ["연계버스 이용 더미"])):
        m = sm.OLS(x[Y], sm.add_constant(x[xs])).fit(cov_type="HC3")
        for v in xs:
            rows.append({"시간": nm, "모형": tag, "변수": v, "계수": m.params[v], "p": m.pvalues[v]})
        rows += [{"시간": nm, "모형": tag, "변수": k, "계수": val, "p": np.nan} for k, val in
                 (("격자 수", m.nobs), ("R²", m.rsquared), ("수정된 R²", m.rsquared_adj), ("F", m.fvalue))] + \
                [{"시간": nm, "모형": tag, "변수": "모형 p", "계수": m.f_pvalue, "p": np.nan}]
R = pd.DataFrame(rows)
R.round(4).to_csv(OUT / "S12_광역OLS_연계더미_비교.csv", index=False, encoding="utf-8-sig")
W = R.pivot_table(index="변수", columns=["시간", "모형"], values=["계수", "p"], sort=False)
pd.set_option("display.width", 250); print(W.round(3).to_string())

# 참고: 맨–휘트니는 권역 안에서 비교했으므로, 권역 더미(대곡·킨텍스, 기준 운정)를 함께 넣은 경우도 확인
print("\n[참고] + 권역 더미 함께")
for nm, (Y, comp, tt, feed) in spec.items():
    x = d.rename(columns={comp: "경쟁", tt: "통행"}).copy()
    x["연계버스 이용 더미"] = (x[feed] > 0).astype(int)
    x = x.dropna(subset=base + [Y])
    m = sm.OLS(x[Y], sm.add_constant(x[base + ["연계버스 이용 더미", "대곡", "킨텍스"]])).fit(cov_type="HC3")
    print(nm, "더미 계수 %.3f p %.3f / R² %.3f" % (m.params["연계버스 이용 더미"], m.pvalues["연계버스 이용 더미"], m.rsquared))
