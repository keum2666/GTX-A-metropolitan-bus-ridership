"""⑬ 노선도(경기도 버스정보 GBIS) 기준 '연계버스 노선 유무'
1) GTX역 정류장(운정중앙역·킨텍스역·대곡역, 미정차 제외)을 지나는 노선 = getBusStationViaRouteListv2
2) 광역·직행 제외 (마을·일반·좌석 시내버스만)
3) 각 노선의 경유 정류장 = getBusRouteStationListv2
4) 정류장 → 격자: ARS 번호로 교통카드 정류장 ID에 연결해 격자 정류장 목록과 비교 (기본)
   + 보조: 정류장 좌표가 격자 중심에서 동서·남북 125m 이내
5) 교통카드 기준(⑪)과 비교, 권역별 맨–휘트니(노선 있음 vs 없음, 이용 vs 노선있음·안탐)
주의: GBIS는 받는 날(2026-12) 기준 노선이라 2025-11-06과 다를 수 있음. 키는 출력·저장하지 않음.
"""
import json, re, sys, time, urllib.parse, urllib.request
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import mannwhitneyu
sys.stdout.reconfigure(encoding="utf-8")
K = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent; CACHE = OUT / "api_cache"; CACHE.mkdir(exist_ok=True)
KEY = [l.split("=", 1)[1].strip().strip('"') for l in open(K / ".env", encoding="utf-8-sig") if l.strip().startswith("DATA_GO_KR_KEY")][0]
B = "https://apis.data.go.kr/6410000/"
PAT = "운정중앙역|킨텍스역|대곡역"

def call(path, key, **p):
    f = CACHE / (path.split("/")[-1] + "_" + "_".join(f"{k}-{v}" for k, v in sorted(p.items())) + ".json")
    if f.exists():
        return json.loads(f.read_text(encoding="utf-8"))
    q = urllib.parse.urlencode({**p, "format": "json"})
    for t in range(3):
        try:
            r = json.loads(urllib.request.urlopen(f"{B}{path}?serviceKey={KEY}&{q}", timeout=30).read().decode("utf-8"))
            break
        except Exception:
            time.sleep(2)
    else:
        raise RuntimeError(f"{path} {p} 실패")
    body = (r.get("response") or {}).get("msgBody") or {}
    rows = body.get(key) or []
    rows = [rows] if isinstance(rows, dict) else rows
    f.write_text(json.dumps(rows, ensure_ascii=False), encoding="utf-8"); time.sleep(0.15)
    return rows

# 1) GTX역 정류장
st = []
for kw in ("운정중앙역", "킨텍스역", "대곡역"):
    st += call("busstationservice/v2/getBusStationListv2", "busStationList", keyword=kw)
st = pd.DataFrame(st).drop_duplicates("stationId")
st = st[st.stationName.str.contains(PAT) & ~st.stationName.str.contains("미정차")]
print("GTX역 정류장", len(st)); print(st[["stationId", "stationName", "mobileNo", "regionName"]].to_string(index=False))

# 2) 지나는 노선
rt = []
for sid in st.stationId:
    for r in call("busstationservice/v2/getBusStationViaRouteListv2", "busRouteList", stationId=sid):
        rt.append({**r, "gtx_station": sid})
rt = pd.DataFrame(rt)
rt.to_csv(OUT / "S13_GTX역_경유노선_전체.csv", index=False, encoding="utf-8-sig")
print("\n노선 유형:", rt.drop_duplicates("routeId").routeTypeName.value_counts().to_dict())
feed = rt[rt.routeTypeName.isin(["마을버스", "일반형시내버스", "좌석형시내버스"])].drop_duplicates("routeId")  # 광역·직행·공항버스·수요응답(유형 없음) 제외
print("연계(마을·일반·좌석) 노선", len(feed), ":", sorted(feed.routeName.astype(str)))

# 3) 노선별 경유 정류장
rs = []
for _, r in feed.iterrows():
    for s in call("busrouteservice/v2/getBusRouteStationListv2", "busRouteStationList", routeId=r.routeId):
        rs.append({"routeId": r.routeId, "routeName": r.routeName, "routeTypeName": r.routeTypeName, **s})
rs = pd.DataFrame(rs)
rs.to_csv(OUT / "S13_연계노선별_경유정류장.csv", index=False, encoding="utf-8-sig")
rs = rs[~rs.stationName.astype(str).str.contains(PAT)]   # GTX역 정류장 자체는 제외
rs["ars"] = rs.mobileNo.astype(str).str.strip().str.lstrip("0")
print("경유 정류장 행", len(rs), "/ 정류장 수", rs.stationId.nunique())

# 4) 격자 연결
bs = pd.read_csv(K / "건수기준_재분석/10_가설검증/stops/BusStop_20251106_파주고양서울일부.csv", dtype=str)
ars2sid = bs.assign(a=bs.sttn_ars_no.str.strip().str.lstrip("0"), s=bs.sttn_id.str.lstrip("0")).dropna(subset=["a"]).groupby("a").s.apply(set).to_dict()
rs["sids"] = rs.ars.map(ars2sid)
print("ARS로 교통카드 정류장 ID에 연결된 행", rs.sids.notna().sum(), "/", len(rs))
route_sids = set().union(*rs.sids.dropna())
cells = pd.read_csv(next((K / "data/processed").glob("16_*")), dtype=str)
cell_stops = {int(c): {x.lstrip("0") for x in re.findall(r"\d{6,}", s)} for c, s in zip(cells["셀 ID"], cells["2025년 정류장 ID"].fillna(""))}
cell_ll = {int(c): (float(a), float(o)) for c, a, o in zip(cells["셀 ID"], cells["중심점 위도"], cells["중심점 경도"])}
rx, ry = rs.x.astype(float).values, rs.y.astype(float).values
def in_cell(i):
    a, o = cell_ll[i]
    return int(((np.abs((ry - a) * 110574) <= 125) & (np.abs((rx - o) * 111320 * np.cos(np.radians(a))) <= 125)).any())

d = pd.read_csv(K / "건수기준_재분석/10_가설검증/tables/H11a_격자별_공급구조_GTX역행.csv", encoding="utf-8-sig").set_index("셀 ID")
d["노선_카드"] = pd.read_csv(K / "건수기준_재분석/11_공급더미/S11_격자별_공급더미.csv", encoding="utf-8-sig").set_index("셀 ID")["공급"].reindex(d.index)
d["노선_GBIS_ID"] = [int(bool(cell_stops.get(i, set()) & route_sids)) for i in d.index]
d["노선_GBIS_좌표"] = [in_cell(i) for i in d.index]
# 각 격자에 서는 연계 노선 이름
names = {}
for i in d.index:
    m = rs.sids.apply(lambda s: isinstance(s, set) and bool(s & cell_stops.get(i, set())))
    names[i] = ",".join(sorted(set(rs.loc[m, "routeName"].astype(str))))
d["GBIS_연계노선"] = pd.Series(names)

pd.set_option("display.width", 220)
for col in ("노선_GBIS_ID", "노선_GBIS_좌표"):
    print(f"\n#### {col}")
    print(pd.crosstab(d["노선_카드"], d[col], rownames=["카드 기준"], colnames=["노선도 기준"], margins=True).to_string())
    for nm, Y, fd in (("일일", "Δ광역", "GTX역행 2025"), ("출근", "Δ광역 출근", "GTX역행 2025 출근")):
        print(f"-- {nm}: 노선도 기준 × 이용(1건 이상)"); print(pd.crosstab(d[col], d[fd] > 0).to_string())
        for g, x in list(d.groupby("권역")) + [("전체", d)]:
            a, b = x[x[col] == 1][Y], x[x[col] == 0][Y]
            use, nr = x[x[fd] > 0][Y], x[(x[fd] == 0) & (x[col] == 1)][Y]
            def mw(p, q):
                return mannwhitneyu(p, q, alternative="less", method="asymptotic", use_continuity=True).pvalue if len(p) and len(q) else np.nan
            print(f"   {g:6s} 노선있음 {len(a):2d}(중앙 {a.median():6.1f}) vs 없음 {len(b):2d}(중앙 {b.median() if len(b) else np.nan:5.1f}) p {mw(a, b):.4f}"
                  f" | 이용 {len(use):2d} vs 노선있음·안탐 {len(nr):2d}(중앙 {nr.median() if len(nr) else np.nan:5.1f}) p {mw(use, nr):.4f}")
bad = d[(d["GTX역행 2025"] > 0) & (d["노선_GBIS_ID"] == 0)]
print("\n[점검] 연계버스 이용이 있는데 노선도 기준 '노선 없음'인 격자:", len(bad)); print(bad[["권역", "GTX역행 2025", "노선_GBIS_좌표"]].to_string())
d[["권역", "노선_카드", "노선_GBIS_ID", "노선_GBIS_좌표", "GBIS_연계노선", "GTX역행 2025", "GTX역행 2025 출근", "Δ광역", "Δ광역 출근"]].to_csv(OUT / "S13_격자별_노선유무_카드vsGBIS.csv", encoding="utf-8-sig")
