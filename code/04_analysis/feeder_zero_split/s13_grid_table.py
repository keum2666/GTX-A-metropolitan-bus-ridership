"""모형 4(세 집단) 격자별 자료표: 126개 격자의 집단, 연계버스 승차건수, ΔB, 독립변수 7개(일일·출근), GBIS 연계 노선"""
import re, sys
from pathlib import Path
import numpy as np, pandas as pd
sys.stdout.reconfigure(encoding="utf-8")
HERE = Path(__file__).resolve().parent; K = HERE.parents[1]
d = pd.read_csv(K / "건수기준_재분석/10_가설검증/tables/H11a_격자별_공급구조_GTX역행.csv", encoding="utf-8-sig").set_index("셀 ID")
g = pd.read_csv(HERE / "S13_격자별_노선유무_카드vsGBIS.csv", encoding="utf-8-sig").set_index("셀 ID").reindex(d.index)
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
comp_pk = pk[pk.has].groupby("cell").comp.mean() * 100
tt_pk = pk[(pk.tt > 0) & (pk.tt <= 240)].groupby("cell").tt.mean()

def grp(route, n):
    return np.where(route == 0, "① 노선 없음", np.where(n == 0, "② 노선 있음·승차기록 없음", "③ 노선 있음·승차기록 있음"))
o = pd.DataFrame(index=d.index)
o["권역"] = d["권역"]
o["노선 있음(GBIS)"] = g["노선_GBIS_ID"]
o["GBIS 연계 노선"] = g["GBIS_연계노선"].fillna("")
o["집단 일일"] = grp(o["노선 있음(GBIS)"], d["GTX역행 2025"])
o["집단 출근"] = grp(o["노선 있음(GBIS)"], d["GTX역행 2025 출근"])
o["연계버스 승차건수 일일"] = d["GTX역행 2025"]
o["연계버스 승차건수 출근"] = d["GTX역행 2025 출근"]
o["회귀 더미 ② 일일"] = ((o["노선 있음(GBIS)"] == 1) & (d["GTX역행 2025"] == 0)).astype(int)
o["회귀 더미 ③ 일일"] = (d["GTX역행 2025"] > 0).astype(int)
o["회귀 더미 ② 출근"] = ((o["노선 있음(GBIS)"] == 1) & (d["GTX역행 2025 출근"] == 0)).astype(int)
o["회귀 더미 ③ 출근"] = (d["GTX역행 2025 출근"] > 0).astype(int)
o["ΔB 일일"] = d["Δ광역"]
o["ΔB 출근"] = d["Δ광역 출근"]
o["GTX역까지 도보시간 log(1+분)"] = d["log(1+GTX역 보행시간)"]
o["IC까지 거리(km)"] = d["IC 도로거리(km)"]
o["목적지 중첩 비율 일일(%)"] = d["GTX 경쟁 목적지 비율(%)"]
o["평균 버스 통행시간 일일(분)"] = d["평균 버스 통행시간(분)"]
o["목적지 중첩 비율 출근(%)"] = comp_pk.reindex(d.index)
o["평균 버스 통행시간 출근(분)"] = tt_pk.reindex(d.index)
o["20~50대 인구(명)"] = d["20~50대 인구(명)"]
o["건축물 연면적 log(1+㎡)"] = d["log(1+건축물 연면적)"]
o["주거지역 비율(%)"] = d["주거지역 비율(%)"]
o["출근 회귀 포함"] = o[["목적지 중첩 비율 출근(%)", "평균 버스 통행시간 출근(분)"]].notna().all(axis=1).map({True: "포함", False: "제외(개통 전 출근 승차 없음)"})
o = o.sort_values(["권역", "집단 일일", "ΔB 일일"])
f = HERE / "S13_모형4_격자별_자료.csv"
o.round(3).to_csv(f, encoding="utf-8-sig")
print("저장:", f, o.shape)
print(o["출근 회귀 포함"].value_counts().to_dict())
print(pd.crosstab(o["집단 일일"], o["권역"]).to_string())
