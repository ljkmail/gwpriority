import streamlit as st
import pandas as pd
import numpy as np
import pymannkendall as mk
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
import os
import plotly.express as px
import plotly.graph_objects as go
import io
import json
from datetime import datetime

# 페이지 설정
st.set_page_config(page_title="지하수 변동실태 우선순위 분석 서비스", layout="wide")

# 한글 폰트 설정
plt.rcParams['font.family'] = 'Malgun Gothic'
plt.rcParams['axes.unicode_minus'] = False

# 데이터 로드 및 전처리 함수
def clean_value(val):
    if pd.isna(val): return np.nan
    s_val = str(val).strip()
    if s_val == "불검출": return 0.0
    if s_val in ["-9999", "미검사", ""]: return np.nan
    try:
        return float(s_val)
    except:
        return np.nan

@st.cache_data
def preprocess_wq_data(df, wq_standards_json):
    # JSON 문자열로 받아서 캐싱 키로 활용
    std_df = pd.DataFrame(json.loads(wq_standards_json))
    
    df = df.copy()
    # WELLNUM 변환 (1 -> 암반, 2 -> 충적, 그 외 천부, 심부1, 심부2 등은 그대로 유지)
    df['WELLNUM_ORIG'] = df['WELLNUM'].astype(str).str.strip()
    def map_well_type(x):
        if x == '1': return '암반'
        if x == '2': return '충적'
        return x
    df['WELL_TYPE'] = df['WELLNUM_ORIG'].apply(map_well_type)
    
    # 측정소 식별자 생성
    df['STATION'] = df['JIGUNAME'] + " (" + df['WELL_TYPE'] + ")"
    
    # 날짜 처리: 상반기, 하반기 텍스트 처리 포함
    def parse_test_date(row):
        val = str(row['TESTYYMMDD']).strip()
        year_val = str(row['YEAR']).strip() if 'YEAR' in row else ""
        
        if "1분기" in val:
            return pd.to_datetime(f"{year_val}-03-31", errors='coerce')
        elif "2분기" in val:
            return pd.to_datetime(f"{year_val}-06-30", errors='coerce')
        elif "3분기" in val:
            return pd.to_datetime(f"{year_val}-09-30", errors='coerce')
        elif "4분기" in val:
            return pd.to_datetime(f"{year_val}-12-31", errors='coerce')
        elif "상반기" in val:
            return pd.to_datetime(f"{year_val}-03-01", errors='coerce')
        elif "하반기" in val:
            return pd.to_datetime(f"{year_val}-09-01", errors='coerce')
        else:
            return pd.to_datetime(val, errors='coerce')

    df['TESTYYMMDD'] = df.apply(parse_test_date, axis=1)
    df = df.dropna(subset=['TESTYYMMDD'])
    df['YEAR'] = df['TESTYYMMDD'].dt.year
    # 수치화
    for col in df.columns:
        if col in ['STATION', 'JIGUNAME', 'WELLNUM', 'TESTYYMMDD', 'YEAR', 'WELLNUM_ORIG', 'WELL_TYPE']: continue
        df[col] = df[col].apply(clean_value)
    
    # [수정] 날짜순 정렬 (추세 분석의 정확성을 위해 필수)
    df = df.sort_values('TESTYYMMDD').reset_index(drop=True)
    return df

@st.cache_data
def preprocess_wl_data(df):
    df = df.copy()
    # WELLNUM 변환
    df['WELLNUM_ORIG'] = df['WELLNUM'].astype(str).str.strip()
    def map_well_type(x):
        if x == '1': return '암반'
        if x == '2': return '충적'
        return x
    df['WELL_TYPE'] = df['WELLNUM_ORIG'].apply(map_well_type)
    # 수질 측정소명과 매칭을 위해 동일한 식별자 생성
    df['STATION'] = df['JIGUNAME'] + " (" + df['WELL_TYPE'] + ")"
    # 날짜 처리
    df['YMD'] = pd.to_datetime(df['YMD'], errors='coerce')
    df = df.dropna(subset=['YMD'])
    df['YEAR'] = df['YMD'].dt.year
    # 수위 데이터 수치화
    if 'ELEV' in df.columns:
        df['ELEV'] = df['ELEV'].apply(clean_value)
    # JIGUNAME 정렬 오류 방지 (TypeError)
    df['JIGUNAME'] = df['JIGUNAME'].astype(str).str.strip()
    return df

# 추세 분석 함수 (Mann-Kendall & Theil-Sen) - 수질용
def perform_trend_analysis(data_series):
    clean_series = data_series.dropna()
    n = len(clean_series)
    if n < 3: return "Not Enough Data", np.nan, np.nan
    try:
        res = mk.original_test(clean_series)
        return res.trend, res.p, res.slope
    except: return "Error", np.nan, np.nan

# 수위 추세 분석 (선형회귀 & T-test)
def perform_wl_regression(df_stn):
    # 유효 데이터 확인
    df_valid = df_stn.dropna(subset=['ELEV'])
    
    if len(df_valid) < 5: return None
    
    # 시간(날짜)을 수치로 변환 (Regression 용)
    x = (df_valid['YMD'] - df_valid['YMD'].min()).dt.days.values
    y = df_valid['ELEV'].values
    
    slope_per_day, intercept, r_value, p_value, std_err = stats.linregress(x, y)
    
    # [요구사항] 기울기 단위를 meter/day에서 meter/year로 변경
    slope_per_year = slope_per_day * 365.25
    
    # 하강 추세 단측 검정 (Slope < 0 이며 p/2 < 0.05)
    # linregress는 양측 검정이므로 p값을 2로 나누어 단측 검정
    one_sided_p = p_value / 2 if slope_per_day < 0 else 1 - (p_value / 2)
    
    return {
        'slope': slope_per_year,
        'p_value': one_sided_p,
        'last_val': y[-1] if len(y) > 0 else np.nan,
        'gennum': df_stn['GENNUM'].iloc[0] if 'GENNUM' in df_stn.columns else "N/A"
    }

# 이상값 판단 도우미 (상단/하단 선택 가능)
def identify_outliers(series, k, side='upper'):
    if len(series) < 4: return pd.Series([False] * len(series), index=series.index)
    q1 = series.quantile(0.25)
    q3 = series.quantile(0.75)
    iqr = q3 - q1
    if side == 'upper':
        bound = q3 + k * iqr
        return (series > bound)
    else: # lower
        bound = q1 - iqr * k # 수정된 부분: 통일성 있는 변수 사용
        return (series < bound)

# 수질기준 데이터
WQ_STANDARDS_DATA = [
    {"항목": "NO3N(질산성질소)", "수질기준": "20 이하"},
    {"항목": "CL(염소)", "수질기준": "250 이하"},
    {"항목": "CD(카드뮴)", "수질기준": "0.01 이하"},
    {"항목": "ASS(비소)", "수질기준": "0.05 이하"},
    {"항목": "CN(시안)", "수질기준": "ND"},
    {"항목": "HG(수은)", "수질기준": "ND"},
    {"항목": "DIAZN(다이아지논)", "수질기준": "0.02 이하"},
    {"항목": "PARAT(파라티온)", "수질기준": "0.06 이하"},
    {"항목": "PHENOL(페놀)", "수질기준": "0.005 이하"},
    {"항목": "PB(납)", "수질기준": "0.1 이하"},
    {"항목": "CR(크롬)", "수질기준": "0.05 이하"},
    {"항목": "PCE(테트라클로로에틸렌)", "수질기준": "0.01 이하"},
    {"항목": "TCE(트리클로로에틸렌)", "수질기준": "0.03 이하"},
    {"항목": "TCET(1.1.1-트리클로로에탄)", "수질기준": "0.15 이하"},
    {"항목": "BENZENE(벤젠)", "수질기준": "0.015 이하"},
    {"항목": "TOLUENE(톨루엔)", "수질기준": "1 이하"},
    {"항목": "ETILBEN(에틸벤젠)", "수질기준": "0.45 이하"},
    {"항목": "XYLENE(크실렌)", "수질기준": "0.75 이하"},
    {"항목": "PH", "수질기준": "5.8이상 8.5 이하"}
]

def main():
    st.title("📊 지하수 변동실태 우선순위 분석 서비스")
    
    # 데이터 입력 섹션 (사이드바)
    st.sidebar.header("📁 데이터 입력")
    uploaded_wl = st.sidebar.file_uploader("수위분석데이터 (CSV, Parquet)", type=["csv", "parquet"])
    uploaded_wq = st.sidebar.file_uploader("수질분석데이터 (CSV, Parquet)", type=["csv", "parquet"])
    
    if not uploaded_wq or not uploaded_wl:
        st.info("👋 왼쪽 사이드바에서 **수질** 및 **수위** 데이터를 모두 입력해주세요.")
        return

# 분석 결과 캐싱 함수들
@st.cache_data
def get_wl_results_cached(wl_df, wl_valid_stns):
    wl_results = []
    for stn in wl_valid_stns:
        res = perform_wl_regression(wl_df[wl_df['STATION'] == stn])
        if res:
            wl_results.append({
                'GENNUM': res['gennum'],
                'STATION': stn, 
                '기울기': res['slope'], 
                'p_raw': res['p_value'],
                '유의수준': round(res['p_value'], 2),
                'LastValue': res['last_val']
            })
    return wl_results

@st.cache_data
def get_wq_trend_results_cached(wq_df, wq_valid_stns, col):
    wq_trend_res = []
    for stn in wq_valid_stns:
        t, p, s = perform_trend_analysis(wq_df[wq_df['STATION'] == stn][col])
        if t == 'increasing':
            wq_trend_res.append({
                'STATION': stn, 
                'Sen_Slope': s, 
                'Kendall Test': t.upper(), 
                'LastValue': wq_df[wq_df['STATION'] == stn][col].iloc[-1]
            })
    return wq_trend_res

@st.cache_data
def get_wq_exceedance_results_cached(wq_df, wq_valid_stns, start_yr, end_yr, std_limit_map):
    ex_results = []
    wq_filtered = wq_df[(wq_df['YEAR'] >= start_yr) & (wq_df['YEAR'] <= end_yr)]
    
    for stn in wq_valid_stns:
        stn_data = wq_filtered[wq_filtered['STATION'] == stn]
        total_days = stn_data['TESTYYMMDD'].nunique()
        ex_days = 0
        details_map = {}
        
        if not stn_data.empty:
            for date, day_df in stn_data.groupby('TESTYYMMDD'):
                is_day_exceeded = False
                for col_name, limits in std_limit_map.items():
                    target = [c for c in wq_df.columns if col_name in c.upper()]
                    if target:
                        val = day_df[target[0]].iloc[0]
                        if pd.isna(val): continue
                        is_ex = False
                        if len(limits) == 2:
                            if val < limits[0] or val > limits[1]: is_ex = True
                        else:
                            if val > limits[0]: is_ex = True
                        if is_ex:
                            is_day_exceeded = True
                            details_map[col_name] = details_map.get(col_name, 0) + 1
                if is_day_exceeded:
                    ex_days += 1
        
        detail_str = ", ".join([f"{k}: {v}" for k, v in details_map.items()])
        detail_sum = sum(details_map.values())
        ex_results.append({
            'STATION': stn, 
            'Total_Ex_Days': ex_days,
            'Total_Analysis_Days': total_days,
            'Detail': detail_str,
            'Detail_Sum': detail_sum
        })
    return ex_results

# 데이터 로드 헬퍼 함수
@st.cache_data
def load_data(file_content, file_name):
    # file_content: bytes
    if file_name.endswith('.parquet'):
        return pd.read_parquet(io.BytesIO(file_content))
    
    encodings = ['utf-8', 'cp949', 'euc-kr']
    last_error = None
    for enc in encodings:
        try:
            return pd.read_csv(io.BytesIO(file_content), encoding=enc)
        except UnicodeDecodeError:
            continue
        except Exception as e:
            last_error = e
            continue
            
    if last_error:
        st.error(f"파일 로드 중 오류 발생: {last_error}")
    return None

def main():
    st.title("📊 지하수 변동실태 우선순위 분석 서비스")
    
    # 데이터 입력 섹션 (사이드바)
    st.sidebar.header("📁 데이터 입력")
    uploaded_wl = st.sidebar.file_uploader("수위분석데이터 (CSV, Parquet)", type=["csv", "parquet"])
    uploaded_wq = st.sidebar.file_uploader("수질분석데이터 (CSV, Parquet)", type=["csv", "parquet"])
    
    if not uploaded_wq or not uploaded_wl:
        st.info("👋 왼쪽 사이드바에서 **수질** 및 **수위** 데이터를 모두 입력해주세요.")
        return

    # [1] 데이터 로드 (캐시 활용)
    # 로딩 자체는 매우 빠르거나 이미 캐시되어 있을 것이므로 상태창 없이 진행
    try:
        df_wq_raw = load_data(uploaded_wq.getvalue(), uploaded_wq.name)
        df_wl_raw = load_data(uploaded_wl.getvalue(), uploaded_wl.name)
        
        if df_wq_raw is None or df_wl_raw is None:
            st.error("데이터를 로드하는 데 실패했습니다.")
            return
            
        std_json = json.dumps(WQ_STANDARDS_DATA)
        std_df = pd.DataFrame(WQ_STANDARDS_DATA)
        
        wq_df = preprocess_wq_data(df_wq_raw, std_json)
        wl_df = preprocess_wl_data(df_wl_raw)
    except Exception as e:
        st.error(f"❌ 데이터 초기화 중 오류 발생: {e}")
        return

    # [2] 분석 설정 (데이터 기반 동적 설정)
    st.sidebar.divider()
    st.sidebar.header("⚙️ 분석 설정")
    whisker_k = st.sidebar.number_input("이상값 수염계수(k)", value=1.5, step=0.1, help="이상치를 판별하는 파라미터(한계선+(K*IQR))")
    min_period = st.sidebar.number_input("보유관측기간 기준(년)", min_value=0, value=5)
    
    st.sidebar.divider()
    st.sidebar.subheader("📉 수질분석 기간 설정")
    last_year = int(wq_df['YEAR'].max()) if not wq_df.empty else datetime.now().year
    ex_end_year = st.sidebar.number_input("종료 연도", value=last_year)
    ex_start_year = st.sidebar.number_input("시작 연도", value=ex_end_year - 4)

    # [3] 무거운 분석 작업 (st.status 표시)
    with st.status("🚀 분석 진행 중...", expanded=True) as status:
        try:
            # 유효 측정소 추출
            st.write("🔍 유효 관측소를 선별하고 있습니다...")
            wq_periods = wq_df.groupby('STATION')['YEAR'].agg(['min', 'max'])
            wq_valid_stns = wq_periods[(wq_periods['max'] - wq_periods['min']) >= min_period].index.tolist()
            
            wl_periods = wl_df.groupby('STATION')['YEAR'].agg(['min', 'max'])
            wl_valid_stns = wl_periods[(wl_periods['max'] - wl_periods['min']) >= min_period].index.tolist()

            # 상세 분석 수행
            st.write("💧 수위 변동 추세를 분석하고 있습니다...")
            wl_results = get_wl_results_cached(wl_df, wl_valid_stns)
            
            st.write("📈 수질 오염 추세를 분석하고 있습니다 (CL, NO3N)...")
            wq_trend_data = {}
            for col in ['CL', 'NO3N']:
                if col in wq_df.columns:
                    wq_trend_data[col] = get_wq_trend_results_cached(wq_df, wq_valid_stns, col)
            
            st.write("⚠️ 수질 기준 초과 여부를 확인하고 있습니다...")
            std_limit_map = {}
            for _, r in std_df.iterrows():
                try:
                    import re
                    item_name = str(r['항목']).split('(')[0].upper()
                    nums = re.findall(r"[-+]?\d*\.\d+|\d+", str(r['수질기준']))
                    if nums: std_limit_map[item_name] = [float(n) for n in nums]
                    elif "ND" in str(r['수질기준']).upper(): std_limit_map[item_name] = [0.0]
                except: pass
            
            ex_results = get_wq_exceedance_results_cached(wq_df, wq_valid_stns, ex_start_year, ex_end_year, std_limit_map)
            
            status.update(label="✅ 분석 완료! 아래 탭에서 결과를 확인하세요.", state="complete", expanded=False)
            
        except Exception as e:
            status.update(label="❌ 분석 중 오류 발생", state="error", expanded=True)
            st.error(f"오류 상세: {e}")
            return

    # [복원] 분석 대상 통계 표시 및 상세 설정 (사이드바)
    valid_wq_df = wq_df[wq_df['STATION'].isin(wq_valid_stns)]
    if not valid_wq_df.empty:
        unique_jigu_info = valid_wq_df.drop_duplicates(['JIGUNAME', 'WELL_TYPE'])
        total_jigu_count = unique_jigu_info['JIGUNAME'].nunique()
        rock_stn_count = valid_wq_df[valid_wq_df['WELL_TYPE'] == '암반']['JIGUNAME'].nunique()
        soil_stn_count = valid_wq_df[valid_wq_df['WELL_TYPE'] == '충적']['JIGUNAME'].nunique()
        rock1_stn_count = valid_wq_df[valid_wq_df['WELL_TYPE'] == '심부1']['JIGUNAME'].nunique()
        rock2_stn_count = valid_wq_df[valid_wq_df['WELL_TYPE'] == '심부2']['JIGUNAME'].nunique()
        soil1_stn_count = valid_wq_df[valid_wq_df['WELL_TYPE'] == '천부']['JIGUNAME'].nunique()
        st.sidebar.success(f"✅ {min_period}년 이상 관측자료 보유: {total_jigu_count}개소")
        st.sidebar.caption(f"(암반: {rock_stn_count}, 심부1: {rock1_stn_count}, 심부2: {rock2_stn_count}, 충적: {soil_stn_count}, 천부: {soil1_stn_count})")

    
    # 탭 구성 (요구사항대로 8개)
    tabs = st.tabs(["🚩 조사순위", "💧 수위추세분석", "📈 수질추세분석", "⚠️ 수질기준초과분석", "📉 수위추세그래프", "📊 수질추세그래프", "📁 수위데이터", "📋 수질데이터"])
    tab_priority, tab_wl_trend, tab_wq_trend, tab_wq_exceed, tab_wl_graph, tab_wq_graph, tab_wl_data, tab_wq_data_view = tabs

    # 공통 데이터 딕셔너리 (조사순위용)
    priority_map = {} # {STATION: {'REASON': [], 'RANK_SCORE': []}}
    groups_data = {} # {그룹명: DataFrame}
    top_ex_stn = None # 수질 초과 1순위 관측소 (그래프 기본값용)

    # 수질 항목과 기준치 매핑 (이미 위에서 생성함)

    # --- [수위추세분석] ---
    with tab_wl_trend:
        st.header("💧 수위추세분석 (선형회귀 & T-검정)")
        wl_results = get_wl_results_cached(wl_df, wl_valid_stns)
        
        if wl_results:
            wl_trend_df = pd.DataFrame(wl_results)
            # 원본값 기준으로 필터링
            down_df = wl_trend_df[wl_trend_df['p_raw'] <= 0.05].copy()
            if not down_df.empty:
                down_df['이상값 여부'] = identify_outliers(down_df['기울기'], whisker_k, side='lower').apply(lambda x: '이상값' if x else '')
                outlier_count = (down_df['이상값 여부'] == '이상값').sum()
                
                c1, c2 = st.columns([1.2, 1])
                with c1:
                    st.write(f"**수위하강추세 측정소 분포 (하단 이상치 측정소 {outlier_count}개)**")
                    fig = px.box(down_df, y='기울기', hover_data=['STATION'], points="outliers", color_discrete_sequence=['#16a085'])
                    st.plotly_chart(fig, use_container_width=True)
                with c2:
                    st.write("**수위하강 측정소 목록**")
                    cols = ['GENNUM', 'STATION', '기울기', '유의수준', 'LastValue', '이상값 여부']
                    display_wl = down_df.sort_values('기울기')[cols].reset_index(drop=True)
                    display_wl.insert(0, '순위', range(1, len(display_wl) + 1))
                    display_wl['유의수준'] = display_wl['유의수준'].apply(lambda x: f"{x:.2f}")
                    st.dataframe(display_wl, use_container_width=True, height=400, hide_index=True)
                
                groups_data['수위하강'] = down_df[down_df['이상값 여부'] == '이상값'].sort_values('기울기')
            else: st.info("유의미한 수위 하강 추세 측정소가 없습니다. (p-value <= 0.05 기준)")
        else: st.info("분석 가능한 수위 데이터가 부족합니다.")

    # --- [수질추세분석] ---
    with tab_wq_trend:
        st.header("📈 수질추세분석 (CL & NO3N)")
        for col in ['CL', 'NO3N']:
            if col not in wq_df.columns: continue
            wq_trend_res = get_wq_trend_results_cached(wq_df, wq_valid_stns, col)
            
            if wq_trend_res:
                wq_t_df = pd.DataFrame(wq_trend_res)
                wq_t_df['이상값 여부'] = identify_outliers(wq_t_df['Sen_Slope'], whisker_k, side='upper').apply(lambda x: '이상값' if x else '')
                outl_count = (wq_t_df['이상값 여부'] == '이상값').sum()
                
                st.subheader(f"🔹 {col} 분석")
                c1, c2 = st.columns([1.2, 1])
                with c1:
                    st.write(f"**{col} 상승추세 측정소 분포 (상단 이상치 {outl_count}개)**")
                    fig = px.box(wq_t_df, y='Sen_Slope', hover_data=['STATION'], points="outliers", color_discrete_sequence=['#2980b9'])
                    st.plotly_chart(fig, use_container_width=True)
                with c2:
                    st.write(f"**{col} 상승추세 측정소 목록**")
                    display_wq_t = wq_t_df.sort_values('Sen_Slope', ascending=False).reset_index(drop=True)
                    display_wq_t.insert(0, '순위', range(1, len(display_wq_t) + 1))
                    st.dataframe(display_wq_t[['순위', 'STATION', 'Sen_Slope', 'Kendall Test', 'LastValue', '이상값 여부']], use_container_width=True, height=350, hide_index=True)
                
                groups_data[col] = wq_t_df[wq_t_df['이상값 여부'] == '이상값'].sort_values('Sen_Slope', ascending=False)

    # --- [수질기준초과분석] ---
    with tab_wq_exceed:
        st.header("⚠️ 수질기준초과분석")
        ex_results = get_wq_exceedance_results_cached(wq_df, wq_valid_stns, ex_start_year, ex_end_year, std_limit_map)
        
        if ex_results:
            ex_df_res = pd.DataFrame(ex_results)
            # [요구사항] 이상값 판단: 분석일의 50% 이상 초과 시
            ex_df_res['이상값 여부'] = ex_df_res.apply(
                lambda x: '이상값' if x['Total_Analysis_Days'] > 0 and (x['Total_Ex_Days'] / x['Total_Analysis_Days'] >= 0.5) else '', axis=1
            )
            
            # [요구사항] 수질 초과 1순위 관측소 저장 (정렬 순서 반영: 초과일수 -> 상세내용합계)
            if not ex_df_res.empty:
                sorted_ex_for_top = ex_df_res.sort_values(['Total_Ex_Days', 'Detail_Sum'], ascending=False)
                top_ex_stn = sorted_ex_for_top.iloc[0]['STATION']
            
            # [요구사항] Boxplot 삭제 (c1, c2 구조 대신 목록만 표출하거나 구조 변경)
            st.write("**수질 초과 측정소 목록 (전체)**")
            # [요구사항] 헤더 및 정렬 수정
            display_ex_df = ex_df_res.sort_values(['Total_Ex_Days', 'Detail_Sum'], ascending=False).reset_index(drop=True)
            display_ex_df.insert(0, '순위', range(1, len(display_ex_df) + 1))
            
            final_ex_display = display_ex_df[['순위', 'STATION', 'Total_Ex_Days', 'Detail', '이상값 여부']].rename(columns={
                'STATION': '관측소명',
                'Total_Ex_Days': '총 초과횟수(일)',
                'Detail': '상세내용(항목:횟수)'
            })
            st.dataframe(final_ex_display, use_container_width=True, height=600, hide_index=True)
            
            # [요구사항] 조사순위에는 '이상값'만 포함
            groups_data['초과'] = ex_df_res[ex_df_res['이상값 여부'] == '이상값'].sort_values(['Total_Ex_Days', 'Detail_Sum'], ascending=False)

    # --- [조사순위] ---
    with tab_priority:
        st.header("🚩 조사순위 (통합)")
        tier_list = []
        for g_name, g_df in groups_data.items():
            if g_df.empty: continue
            if g_name == '수위하강': g_df['percentile'] = g_df['기울기'].rank(pct=True, ascending=True)
            elif g_name == '초과': g_df['percentile'] = g_df['Total_Ex_Days'].rank(pct=True, ascending=False)
            else: g_df['percentile'] = g_df['Sen_Slope'].rank(pct=True, ascending=False)
            
            for _, row in g_df.iterrows():
                p = row['percentile']
                if p <= 0.34: stage = 1
                elif p <= 0.67: stage = 2
                else: stage = 3
                content = ""
                if g_name == '수위하강': content = f"수위하강(Slope:{row['기울기']:.4f})"
                elif g_name == '초과': content = f"초과(총{row['Total_Ex_Days']}일)"
                else: content = f"{g_name}상승(Slope:{row['Sen_Slope']:.4f})"
                tier_list.append({'STATION': row['STATION'], 'STAGE': stage, 'REASON_GROUP': g_name, 'CONTENT': content})
        
        if tier_list:
            merged = {}
            for item in tier_list:
                stn = item['STATION']
                if stn not in merged: merged[stn] = {'STATION': stn, 'STAGE': item['STAGE'], 'REASON_GROUPS': [item['REASON_GROUP']], 'CONTENTS': [item['CONTENT']]}
                else:
                    if item['STAGE'] < merged[stn]['STAGE']: merged[stn]['STAGE'] = item['STAGE']
                    merged[stn]['REASON_GROUPS'].append(item['REASON_GROUP'])
                    merged[stn]['CONTENTS'].append(item['CONTENT'])
            
            reason_order = {'수위하강': 0, 'CL': 1, 'NO3N': 2, '초과': 3}
            final_priority_data = []
            for stn, data in merged.items():
                sorted_reasons = sorted(data['REASON_GROUPS'], key=lambda x: reason_order.get(x, 99))
                final_priority_data.append({
                    'STATION': stn, 'STAGE': data['STAGE'], 'PRIMARY_REASON_GROUP': sorted_reasons[0],
                    'REASON_GROUPS_STR': ", ".join(sorted(set(data['REASON_GROUPS']), key=lambda x: reason_order.get(x, 99))),
                    'CONTENTS_STR': " | ".join(data['CONTENTS'])
                })
            
            p_df = pd.DataFrame(final_priority_data)
            p_df['SORT_KEY_REASON'] = p_df['PRIMARY_REASON_GROUP'].apply(lambda x: reason_order.get(x, 99))
            p_df = p_df.sort_values(by=['STAGE', 'SORT_KEY_REASON']).reset_index(drop=True)
            p_df.insert(0, '조사순위', range(1, len(p_df) + 1))
            
            final_display_df = p_df[['조사순위', 'STAGE', 'STATION', 'REASON_GROUPS_STR', 'CONTENTS_STR']].rename(columns={'STAGE': '조사단계', 'STATION': '관측소명', 'REASON_GROUPS_STR': '사유', 'CONTENTS_STR': '내용'})
            final_display_df['조사단계'] = final_display_df['조사단계'].apply(lambda x: f"{x}단계")
            st.dataframe(final_display_df, use_container_width=True, hide_index=True)
        else: st.info("추출된 대상(이상값)이 없습니다. 이상값 수염계수(k)를 조정해 보세요.")

    # --- [수위추세그래프] ---
    with tab_wl_graph:
        st.header("📉 수위추세그래프")
        if wl_valid_stns:
            default_idx = 0
            if '수위하강' in groups_data and not groups_data['수위하강'].empty:
                top_stn = groups_data['수위하강'].iloc[0]['STATION']
                if top_stn in wl_valid_stns: default_idx = wl_valid_stns.index(top_stn)
                
            sel_stn_wl = st.selectbox("수위 측정소 선택", wl_valid_stns, index=default_idx)
            stn_wl_data = wl_df[wl_df['STATION'] == sel_stn_wl].sort_values('YMD')
            fig = go.Figure()
            fig.add_trace(go.Scatter(x=stn_wl_data['YMD'], y=stn_wl_data['ELEV'], mode='markers+lines', name='실측치', marker=dict(size=4)))
            
            res = perform_wl_regression(stn_wl_data)
            if res:
                x_days = (stn_wl_data['YMD'] - stn_wl_data['YMD'].min()).dt.days
                # [수정] 기울기가 meter/year 단위이므로 시각화를 위해 다시 meter/day로 변환
                slope_per_day = res['slope'] / 365.25
                y_pred = slope_per_day * x_days + (stn_wl_data['ELEV'].dropna().iloc[0] if not stn_wl_data['ELEV'].dropna().empty else 0)
                fig.add_trace(go.Scatter(x=stn_wl_data['YMD'], y=y_pred, mode='lines', name='추세선', line=dict(color='red', width=2)))
                st.plotly_chart(fig, use_container_width=True)
                # [요구사항] 유의수준은 소수점 2자리 까지만 표현
                st.info(f"**분석 결과**: 선형회귀 기울기={res['slope']:.6f}, p-value={res['p_value']:.2f}")
        else: st.info("수위 데이터가 없습니다.")

    # --- [수질추세그래프] ---
    with tab_wq_graph:
        st.header("📊 수질추세그래프")
        if wq_valid_stns:
            # [요구사항] 기본설정 측정소는 수질 초과 1순위 관측소
            default_wq_idx = 0
            if top_ex_stn in wq_valid_stns:
                default_wq_idx = wq_valid_stns.index(top_ex_stn)
            
            sel_stn_wq = st.selectbox("수질 측정소 선택", wq_valid_stns, index=default_wq_idx)
            std_items_only = [str(r['항목']).split('(')[0].upper() for _, r in std_df.iterrows()]
            wq_cols = [c for c in wq_df.columns if any(item in c.upper() for item in std_items_only)]
            sorted_wq_cols = sorted(wq_cols)
            
            # [요구사항] 항목선택은 CL로 수정
            default_item_idx = 0
            cl_hits = [i for i, c in enumerate(sorted_wq_cols) if 'CL' in c.upper()]
            if cl_hits: default_item_idx = cl_hits[0]
            
            sel_item_wq = st.selectbox("항목 선택", sorted_wq_cols, index=default_item_idx)
            
            stn_wq_plot = wq_df[wq_df['STATION'] == sel_stn_wq].sort_values('TESTYYMMDD')
            fig = px.line(stn_wq_plot, x='TESTYYMMDD', y=sel_item_wq, markers=True, title=f"{sel_stn_wq} 추세")
            
            matched_item = next((k for k in std_limit_map.keys() if k in sel_item_wq.upper()), None)
            if matched_item is not None:
                limits = std_limit_map[matched_item]
                colors = ['red', 'orange']
                for i, l in enumerate(limits):
                    fig.add_hline(y=l, line_dash="dash", line_color=colors[i % 2], annotation_text=f"기준({l})")
            
            st.plotly_chart(fig, use_container_width=True)
            
            t, p, s = perform_trend_analysis(stn_wq_plot[sel_item_wq])
            c1, c2, c3 = st.columns(3)
            with c1: st.metric("추세 (Trend)", t.upper())
            with c2: st.metric("Sen's Slope", f"{s:.4f}")
            with c3: st.metric("Mann-Kendall p-value", f"{p:.4f}")

    # --- [수위데이터] ---
    with tab_wl_data:
        st.header("📁 수위데이터")
        jigu_vals = [x for x in wl_df['JIGUNAME'].unique() if pd.notna(x) and x != 'nan']
        jigu_wl = sorted(jigu_vals)
        c1, c2 = st.columns(2)
        with c1: sel_jigu_wl = st.multiselect("지구명 필터 (수위)", jigu_wl)
        with c2: sel_type_wl = st.multiselect("공구구분 필터", options=['암반', '충적'])
        view_wl = wl_df.copy()
        if sel_jigu_wl: view_wl = view_wl[view_wl['JIGUNAME'].isin(sel_jigu_wl)]
        if sel_type_wl: view_wl = view_wl[view_wl['WELL_TYPE'].isin(sel_type_wl)]
        st.dataframe(view_wl, use_container_width=True)

    # --- [수질데이터] ---
    with tab_wq_data_view:
        st.header("📋 수질데이터")
        jigu_vals_wq = [x for x in wq_df['JIGUNAME'].unique() if pd.notna(x) and x != 'nan']
        jigu_wq = sorted(jigu_vals_wq)
        sel_jigu_wq = st.multiselect("지구명 필터 (수질)", jigu_wq)
        view_wq = wq_df[wq_df['JIGUNAME'].isin(sel_jigu_wq)] if sel_jigu_wq else wq_df
        st.dataframe(view_wq, use_container_width=True)

if __name__ == "__main__":
    main()
