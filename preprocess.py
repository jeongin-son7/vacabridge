"""
EduTwin 데이터 전처리 스크립트 (풀버전 — 1~8차년도)
사용법: python preprocess.py
필요 파일 (같은 폴더):
  - KEEPⅡ 1차년도 학생.SAV
  - KEEP2 2차년도 데이터.SAV
  - KEEPⅡ 3차년도 데이터.SAV    (대학 진학)
  - KEEPⅡ 1차년도 가구.SAV
  - KEEP2 4차년도 데이터.sav
  - KEEP2 6차년도 데이터_OPEN.SAV
  - KEEP2 7차년도 데이터_공개용.SAV
  - KEEP2 8차년도 데이터.SAV
  - 학원교습소정보_2026년04월30일기준.csv
  - 학교급_및_시도별__학생_1인당_월평균_사교육비_20260524023729.xlsx
"""

import pandas as pd
import numpy as np
import os

try:
    import pyreadstat
except ImportError:
    print("pip install pyreadstat 후 다시 실행하세요.")
    raise

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
os.makedirs(DATA_DIR, exist_ok=True)

REGION_MAP = {
    1:'서울', 2:'부산', 3:'대구', 4:'인천', 5:'광주',
    6:'대전', 7:'울산', 8:'경기', 9:'강원', 10:'충북',
    11:'충남', 12:'전북', 13:'전남', 14:'경북', 15:'경남', 16:'제주'
}

def safe_load(path, cols):
    """필요한 컬럼만 골라서 SAV 로드. 없는 컬럼은 NaN으로"""
    print(f"  로딩: {os.path.basename(path)}")
    df, _ = pyreadstat.read_sav(path)
    exist = [c for c in cols if c in df.columns]
    missing = [c for c in cols if c not in df.columns]
    if missing:
        print(f"  ⚠ 없는 컬럼: {missing}")
    return df[exist].copy()

# ── 1차 (고2) ──
s1 = safe_load(
    os.path.join(BASE_DIR, 'KEEPⅡ 1차년도 학생.SAV'),
    ['Y16SID','Y16HID','LOCATION','GENDER','Y16STYPE',
     'Y16S02025','Y16S02026','Y16S02027','Y16S02054']
)
s1.columns = ['sid','hid','location','gender','stype',
              'study_wd_w1','study_we_w1','priv_yn_w1','priv_cost_w1']

# ── 2차 (고3) ──
s2 = safe_load(
    os.path.join(BASE_DIR, 'KEEP2 2차년도 데이터.SAV'),
    ['Y16SID','Y17SA02152','Y17SA02153','Y17SA02001','Y17SA02148']
)
s2.columns = ['sid','study_wd_w2','study_we_w2','priv_yn_w2','priv_cost_w2']

# ── 3차 (대학1년) — 대학 진학 여부 ──
s3 = safe_load(
    os.path.join(BASE_DIR, 'KEEPⅡ 3차년도 데이터.SAV'),
    ['Y16SID','Y19SY01001','Y19SY01003']
)
s3.columns = ['sid','final_edu_w3','curr_edu_w3']

# ── 4차 (대학2년) ──
s4 = safe_load(
    os.path.join(BASE_DIR, 'KEEP2 4차년도 데이터.sav'),
    ['Y16SID','Y20SY01001','Y20SY01003']
)
s4.columns = ['sid','final_edu_w4','curr_edu_w4']

# ── 6차 (대학4년) — 대학 정보 ──
s6 = safe_load(
    os.path.join(BASE_DIR, 'KEEP2 6차년도 데이터_OPEN.SAV'),
    ['Y16SID','Y22SY01001','Y22SY01002','Y22SB02001','Y22SB03003']
)
s6.columns = ['sid','final_edu_w6','curr_edu_w6','univ_type_w6','admission_type_w6']

# ── 7차 (사회초년생) — 취업/소득 ──
s7 = safe_load(
    os.path.join(BASE_DIR, 'KEEP2 7차년도 데이터_공개용.SAV'),
    ['Y16SID','Y23SH01001','Y23SH02039','Y23SY01001','Y23SY01002']
)
s7.columns = ['sid','employed_w7','monthly_income_w7','final_edu_w7','curr_edu_w7']

# ── 8차 (직장인) — 최신 취업/소득 ──
s8 = safe_load(
    os.path.join(BASE_DIR, 'KEEP2 8차년도 데이터.SAV'),
    ['Y16SID','Y24SH01001','Y24SH02039','Y24SY01001','Y24SY01002']
)
s8.columns = ['sid','employed_w8','monthly_income_w8','final_edu_w8','curr_edu_w8']

# ── 가구 ──
hh = safe_load(
    os.path.join(BASE_DIR, 'KEEPⅡ 1차년도 가구.SAV'),
    ['Y16HID','W16H06001']
)
hh.columns = ['hid','hh_income']

# ── 병합 ──
print("\n병합 중...")
m = s1.merge(s2, on='sid', how='inner')
m = m.merge(hh, on='hid', how='left')
m = m.merge(s3, on='sid', how='left')
m = m.merge(s4, on='sid', how='left')
m = m.merge(s6, on='sid', how='left')
m = m.merge(s7, on='sid', how='left')
m = m.merge(s8, on='sid', how='left')

# ── 음수 → NaN ──
for col in m.select_dtypes(include=[np.number]).columns:
    m.loc[m[col] < 0, col] = np.nan

# ── 단위 변환 ──
m['priv_cost_w1'] = m['priv_cost_w1'] / 10000
m['priv_cost_w2'] = m['priv_cost_w2'] / 10000

# ── 소득분위 ──
m['income_q'] = pd.qcut(
    m['hh_income'], 5, labels=['Q1','Q2','Q3','Q4','Q5'], duplicates='drop'
).astype(str)

# ── 시도명 ──
m['sido'] = m['location'].map(REGION_MAP)

# ── 변화량 ──
m['d_study_wd'] = m['study_wd_w2'] - m['study_wd_w1']
m['d_priv_cost'] = m['priv_cost_w2'] - m['priv_cost_w1']

# ── 대학 진학 여부 파생 ──
# curr_edu_w3: 2=전문대, 3=4년제 대학, 4=대학원 석사, 5=대학원 박사
def classify_univ(row):
    edu = row.get('curr_edu_w3', np.nan)
    if pd.isna(edu): return '미상'
    edu = int(edu)
    if edu == 1: return '고졸취업/재수'
    if edu == 2: return '전문대'
    if edu in [3, 4, 5]: return '4년제+'
    return '기타'

m['univ_track'] = m.apply(classify_univ, axis=1)

# ── 최종학력 (8차 기준, 없으면 7차) ──
def get_final_edu(row):
    for col in ['final_edu_w8','final_edu_w7','final_edu_w6']:
        v = row.get(col, np.nan)
        if not pd.isna(v) and v > 0:
            return int(v)
    return np.nan

EDU_LABEL = {
    1:'고졸', 2:'전문대졸', 3:'전문대졸',
    4:'전문대졸', 5:'4년제졸', 6:'석사', 7:'박사'
}
m['final_edu_label'] = m.apply(get_final_edu, axis=1).map(EDU_LABEL)

# ── 취업 여부 (8차 기준) ──
# employed: 1=취업, 2=미취업
m['employed'] = m['employed_w8'].fillna(m['employed_w7'])
m['is_employed'] = (m['employed'] == 1).astype(float)
m['is_employed'] = m['is_employed'].where(m['employed'].notna(), np.nan)

# ── 월 소득 (8차 기준, 없으면 7차) ──
m['monthly_income'] = m['monthly_income_w8'].fillna(m['monthly_income_w7'])
# 음수/0 제거
m.loc[m['monthly_income'] <= 0, 'monthly_income'] = np.nan

# ── 입시 유형 (6차) ──
# admission_type_w6: 1=수시, 2=정시
m['admission_type'] = m['admission_type_w6'].map({1:'수시', 2:'정시'})

# ── 학원 수 ──
print("학원 데이터 결합 중...")
edu_to_sido = {
    '서울특별시교육청':'서울','부산광역시교육청':'부산','대구광역시교육청':'대구',
    '인천광역시교육청':'인천','광주광역시교육청':'광주','대전광역시교육청':'대전',
    '울산광역시교육청':'울산','경기도교육청':'경기','강원특별자치도교육청':'강원',
    '충청북도교육청':'충북','충청남도교육청':'충남',
    '전북특별자치도교육청':'전북','전라북도교육청':'전북',
    '전라남도교육청':'전남','경상북도교육청':'경북','경상남도교육청':'경남',
    '제주특별자치도교육청':'제주','세종특별자치시교육청':'세종'
}
hakwon = pd.read_csv(
    os.path.join(BASE_DIR, '학원교습소정보_2026년04월30일기준.csv'),
    encoding='cp949', low_memory=False
)
h_count = hakwon.groupby('시도교육청명').size().reset_index(name='n')
h_count['sido'] = h_count['시도교육청명'].map(edu_to_sido)
h_count = h_count.groupby('sido')['n'].sum().to_dict()
m['hakwon_count'] = m['sido'].map(h_count).fillna(0).astype(int)

# ── KOSIS ──
print("KOSIS 결합 중...")
kosis = pd.read_excel(
    os.path.join(BASE_DIR, '학교급_및_시도별__학생_1인당_월평균_사교육비_20260524023729.xlsx')
)
kosis = kosis.iloc[1:]
kosis.columns = ['시도명','평균','초등','중학','고등','일반고']
sido_name = {
    '서울특별시':'서울','부산광역시':'부산','대구광역시':'대구','인천광역시':'인천',
    '광주광역시':'광주','대전광역시':'대전','울산광역시':'울산','경기도':'경기',
    '강원특별자치도':'강원','충청북도':'충북','충청남도':'충남','전라북도':'전북',
    '전라남도':'전남','경상북도':'경북','경상남도':'경남','제주특별자치도':'제주'
}
kosis['sido'] = kosis['시도명'].map(sido_name)
kosis['고등'] = pd.to_numeric(kosis['고등'], errors='coerce')
kosis_map = dict(zip(kosis['sido'], kosis['고등']))
m['regional_priv_cost'] = m['sido'].map(kosis_map)

# ── 인프라 수준 ──
median_h = m.groupby('sido')['hakwon_count'].first().median()
m['infra'] = m['hakwon_count'].apply(
    lambda x: 'High Infra' if x >= median_h else 'Low Infra'
)

# ── 저장 ──
out = os.path.join(DATA_DIR, 'keep_merged.csv')
m.to_csv(out, index=False, encoding='utf-8-sig')
print(f"\n✅ keep_merged.csv 저장: {len(m)}행 × {len(m.columns)}열")

# 보조 CSV
hkw_df = pd.DataFrame(list(h_count.items()), columns=['sido','hakwon_count'])
hkw_df.to_csv(os.path.join(DATA_DIR, 'hakwon_by_sido.csv'), index=False, encoding='utf-8-sig')
kosis[['sido','고등']].dropna().rename(columns={'고등':'avg_cost'}).to_csv(
    os.path.join(DATA_DIR, 'kosis_sido.csv'), index=False, encoding='utf-8-sig'
)
print("✅ hakwon_by_sido.csv, kosis_sido.csv 저장")

# 요약
print("\n== 추가 변수 분포 ==")
print("대학 트랙:", m['univ_track'].value_counts().to_dict())
print("최종학력:", m['final_edu_label'].value_counts().to_dict())
print("취업여부 (1=취업):", m['is_employed'].value_counts().to_dict())
print("월소득 통계(만원):")
print(m['monthly_income'].describe())
