"""
VacaBridge — 방학 격차를 잇는 다리 (고2~사회초년생 8년 추적)
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from sklearn.preprocessing import StandardScaler
from sklearn.metrics.pairwise import cosine_similarity

# ══════════════════════════════════════════════
# 페이지 설정
# ══════════════════════════════════════════════
st.set_page_config(
    page_title="VacaBridge",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="collapsed",
)

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Noto+Sans+KR:wght@400;500;700;900&display=swap');
html, body, [class*="css"] { font-family: 'Noto Sans KR', sans-serif; }

.main-title {
    font-size: 2.2rem; font-weight: 900;
    background: linear-gradient(135deg, #1a237e 0%, #1565c0 50%, #0288d1 100%);
    -webkit-background-clip: text; -webkit-text-fill-color: transparent;
}
.sub-title { font-size: 1rem; color: #546e7a; margin-bottom: 1.2rem; }
.metric-card {
    background: linear-gradient(135deg, #f8f9ff, #eef2ff);
    border: 1px solid #c5cae9; border-radius: 12px;
    padding: 1rem 1.2rem; text-align: center; margin-bottom: 0.5rem;
}
.metric-card .label { font-size: 0.78rem; color: #546e7a; font-weight: 500; }
.metric-card .value { font-size: 1.6rem; font-weight: 900; color: #1a237e; }
.metric-card .delta { font-size: 0.82rem; font-weight: 600; }
.insight-box {
    background: linear-gradient(135deg, #e3f2fd, #f3e5f5);
    border-left: 4px solid #1565c0; border-radius: 0 12px 12px 0;
    padding: 0.9rem 1.2rem; margin: 0.8rem 0; font-size: 0.9rem; color: #1a237e;
}
.twin-card {
    background: linear-gradient(135deg, #e8f5e9, #f1f8e9);
    border: 1px solid #a5d6a7; border-radius: 12px; padding: 1rem 1.3rem; margin: 0.6rem 0;
}
.timeline-step {
    background: white; border: 1px solid #e8eaf6; border-radius: 10px;
    padding: 0.8rem 1rem; margin: 0.4rem 0;
    border-left: 4px solid #1565c0;
}
.section-header {
    font-size: 1.05rem; font-weight: 700; color: #1a237e;
    border-bottom: 2px solid #e8eaf6; padding-bottom: 0.3rem; margin: 1rem 0 0.7rem 0;
}
</style>
""", unsafe_allow_html=True)

# ══════════════════════════════════════════════
# 상수
# ══════════════════════════════════════════════
REGION_MAP = {
    1:'서울', 2:'부산', 3:'대구', 4:'인천', 5:'광주',
    6:'대전', 7:'울산', 8:'경기', 9:'강원', 10:'충북',
    11:'충남', 12:'전북', 13:'전남', 14:'경북', 15:'경남', 16:'제주'
}
STYPE_MAP = {
    1:'일반고', 2:'자율고', 3:'특성화고', 4:'과학고',
    5:'외국어/국제고', 6:'예술고', 7:'체육고', 8:'마이스터고'
}
INCOME_LABELS  = ["하위 (Q1)", "중하위 (Q2)", "중위 (Q3)", "중상위 (Q4)", "상위 (Q5)"]
INCOME_MAP_REV = {v: f"Q{i+1}" for i, v in enumerate(INCOME_LABELS)}
REGION_VALS    = list(REGION_MAP.values())
STYPE_VALS     = list(STYPE_MAP.values())
MATCH_FEATURES = ['income_q_num', 'location', 'stype', 'study_wd_w1', 'study_we_w1', 'priv_yn_w1']
FONT           = dict(family="Noto Sans KR, sans-serif")

# ══════════════════════════════════════════════
# Claude API
# ══════════════════════════════════════════════
try:
    import anthropic
    api_key = st.secrets.get("ANTHROPIC_API_KEY", "")
    if api_key and api_key.startswith("sk-"):
        client = anthropic.Anthropic(api_key=api_key)
        HAS_API = True
    else:
        HAS_API = False
except Exception:
    HAS_API = False

# ══════════════════════════════════════════════
# 데이터 로드
# ══════════════════════════════════════════════
@st.cache_data
def load_data():
    try:
        df = pd.read_csv("data/keep_merged.csv")
    except FileNotFoundError:
        st.error("❌ `data/keep_merged.csv` 파일이 없습니다. `preprocess.py`를 먼저 실행하세요.")
        st.stop()
    df['income_q_num'] = df['income_q'].map({'Q1':1,'Q2':2,'Q3':3,'Q4':4,'Q5':5})
    df_match = df.dropna(subset=MATCH_FEATURES).copy()
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(df_match[MATCH_FEATURES])
    return df, df_match, scaler, X_scaled

df, df_match, scaler, X_scaled = load_data()

# ══════════════════════════════════════════════
# 헬퍼
# ══════════════════════════════════════════════
def get_region_stats(region):
    r = df[df['sido'] == region]
    if len(r) == 0:
        return {'q1_rate':0,'hakwon_count':0,'kosis_cost':0}
    return {
        'q1_rate'     : (r['income_q'] == 'Q1').mean() * 100,
        'hakwon_count': int(r['hakwon_count'].iloc[0]),
        'kosis_cost'  : float(r['regional_priv_cost'].iloc[0]) if 'regional_priv_cost' in r else 0,
    }

def find_twins(income_q, region, stype_label, study_wd, study_we, priv_yn_label):
    stype_num = [k for k,v in STYPE_MAP.items() if v == stype_label][0]
    loc_num   = [k for k,v in REGION_MAP.items() if v == region][0]
    iq_num    = int(income_q[1])
    priv_num  = 1.0 if priv_yn_label == "예" else 2.0
    uv = scaler.transform([[iq_num, loc_num, stype_num, study_wd, study_we, priv_num]])
    sims = cosine_similarity(uv, X_scaled)[0]
    tmp  = df_match.copy()
    tmp['similarity'] = sims
    twins = tmp.nlargest(50, 'similarity').copy()
    twins['study_change'] = twins['study_wd_w2'] - twins['study_wd_w1']
    return twins

def safe_mean(s):
    return float(s.mean()) if len(s) > 0 and not s.isna().all() else 0.0

def make_twin_insight(twins):
    inc  = twins[twins['study_change'] > 0]
    ninc = twins[twins['study_change'] <= 0]
    lines = [
        f"KEEP 데이터 기반 쌍둥이 {len(twins)}명 분석:",
        f"- 자습 늘린 그룹({len(inc)}명): 주 {safe_mean(inc['study_wd_w1']):.1f}h → {safe_mean(inc['study_wd_w2']):.1f}h",
        f"- 자습 안 늘린 그룹({len(ninc)}명): 주 {safe_mean(ninc['study_wd_w1']):.1f}h → {safe_mean(ninc['study_wd_w2']):.1f}h",
    ]
    # 8차년도 결과 추가 (컬럼이 있을 경우)
    if 'monthly_income' in twins.columns:
        inc_income  = safe_mean(inc['monthly_income'].dropna())
        ninc_income = safe_mean(ninc['monthly_income'].dropna())
        if inc_income > 0:
            lines.append(f"- 자습 늘린 그룹 현재 평균 월소득: {inc_income:.0f}만원")
        if ninc_income > 0:
            lines.append(f"- 자습 안 늘린 그룹 현재 평균 월소득: {ninc_income:.0f}만원")
    if 'is_employed' in twins.columns:
        inc_emp  = inc['is_employed'].mean() * 100 if len(inc) > 0 else 0
        ninc_emp = ninc['is_employed'].mean() * 100 if len(ninc) > 0 else 0
        if not np.isnan(inc_emp):
            lines.append(f"- 자습 늘린 그룹 취업률: {inc_emp:.0f}%")
        if not np.isnan(ninc_emp):
            lines.append(f"- 자습 안 늘린 그룹 취업률: {ninc_emp:.0f}%")
    lines.append("- 권장: 현재 대비 주 2~3시간 증가가 현실적이고 효과적")
    return "\n".join(lines)

def styled_fig(fig, title):
    fig.update_layout(
        title=dict(text=title, font=dict(size=14, family="Noto Sans KR")),
        font=FONT, plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)",
        margin=dict(l=30, r=30, t=50, b=30),
        legend=dict(orientation="h", yanchor="bottom", y=-0.35, xanchor="center", x=0.5),
    )
    fig.update_xaxes(showgrid=False)
    fig.update_yaxes(gridcolor="#f0f0f0")
    return fig

# ══════════════════════════════════════════════
# 헤더
# ══════════════════════════════════════════════
st.markdown('<div class="main-title">🌉 VacaBridge — 방학 격차를 잇는 다리</div>', unsafe_allow_html=True)
st.markdown('<div class="sub-title">9,157명의 선배 종단 데이터(고2→사회초년생 8년)에서 나와 가장 닮은 선배를 찾아 미래를 예측합니다</div>', unsafe_allow_html=True)
if not HAS_API:
    st.warning("⚠️ API 키 미설정 — 교사 리포트·학습 플래너는 데모 텍스트로 표시됩니다.")

tab1, tab2, tab3, tab4 = st.tabs([
    "📊 격차 대시보드",
    "🔍 쌍둥이 찾기",
    "📝 교사 리포트",
    "📅 학습 플래너",
])

# ══════════════════════════════════════════════════
# TAB 1: 격차 대시보드
# ══════════════════════════════════════════════════
with tab1:
    st.header("📊 교육 격차 현황 대시보드")
    st.caption("KEEP II 9,157명 — 고2(2016)부터 사회초년생(2024)까지 8년 추적")

    m1, m2, m3, m4 = st.columns(4)
    cards = [
        ("Q1 사교육비 변화", "28 → 0만원", "▼ 완전 포기", "#e53935"),
        ("Q5 사교육비 변화", "50 → 38만원", "▼ 일부 유지", "#1565c0"),
        ("자습 증가폭 격차", "Q1+1h vs Q5+2h", "2배 차이", "#e53935"),
        ("사교육 이탈률", "-10.9%p vs -7.4%p", "Q1이 더 많이 이탈", "#e53935"),
    ]
    for col, (label, value, delta, dcolor) in zip([m1,m2,m3,m4], cards):
        with col:
            st.markdown(f"""<div class="metric-card">
            <div class="label">{label}</div>
            <div class="value">{value}</div>
            <div class="delta" style="color:{dcolor};">{delta}</div>
            </div>""", unsafe_allow_html=True)

    st.markdown("---")
    q_labels = ['Q1','Q2','Q3','Q4','Q5']

    # 실제 데이터에서 차트 수치 계산
    cost_w1 = [df[df['income_q']==q]['priv_cost_w1'].median() for q in q_labels]
    cost_w2 = [df[df['income_q']==q]['priv_cost_w2'].median() for q in q_labels]
    wd_w1 = [df[df['income_q']==q]['study_wd_w1'].median() for q in q_labels]
    wd_w2 = [df[df['income_q']==q]['study_wd_w2'].median() for q in q_labels]
    part_w1 = [(df[df['income_q']==q]['priv_yn_w1']==1).mean()*100 for q in q_labels]
    part_w2 = [(df[df['income_q']==q]['priv_yn_w2']==1).mean()*100 for q in q_labels]
    we_w1 = [df[df['income_q']==q]['study_we_w1'].median() for q in q_labels]
    we_w2 = [df[df['income_q']==q]['study_we_w2'].median() for q in q_labels]

    # 차트 1+2
    col1, col2 = st.columns(2)
    with col1:
        fig1 = go.Figure()
        fig1.add_trace(go.Bar(name='고2', x=q_labels, y=cost_w1,
                              marker_color='#90CAF9', text=[f'{v:.0f}만' for v in cost_w1],
                              textposition='outside'))
        fig1.add_trace(go.Bar(name='고3', x=q_labels, y=cost_w2,
                              marker_color='#1565C0', text=[f'{v:.0f}만' for v in cost_w2],
                              textposition='outside'))
        fig1.update_layout(barmode='group', yaxis_title='사교육비(만원/월)')
        styled_fig(fig1, "① 소득분위별 사교육비 변화 (고2→고3)")
        st.plotly_chart(fig1, use_container_width=True)
        st.markdown('<div class="insight-box">💡 Q1은 고3 되면 사교육 <b>완전 포기</b>. 격차가 고3에 더 심화됩니다.</div>', unsafe_allow_html=True)

    with col2:
        fig2 = go.Figure()
        fig2.add_trace(go.Bar(name='고2', x=q_labels, y=wd_w1,
                              marker_color='#FFCC80', text=[f'{v:.1f}h' for v in wd_w1], textposition='outside'))
        fig2.add_trace(go.Bar(name='고3', x=q_labels, y=wd_w2,
                              marker_color='#E65100', text=[f'{v:.1f}h' for v in wd_w2], textposition='outside'))
        fig2.update_layout(barmode='group', yaxis_title='주중 자습(시간/주)')
        styled_fig(fig2, "② 소득분위별 주중 자습시간 변화")
        st.plotly_chart(fig2, use_container_width=True)
        st.markdown('<div class="insight-box">💡 Q1 +1시간, Q5 +2시간 — 자습 증가폭도 소득대로 격차 발생.</div>', unsafe_allow_html=True)

    # 차트 3+4
    col3, col4 = st.columns(2)
    with col3:
        fig3 = go.Figure()
        fig3.add_trace(go.Scatter(name='고2', x=q_labels, y=part_w1, mode='lines+markers',
                                  line=dict(color='#80CBC4', width=2.5), marker=dict(size=9)))
        fig3.add_trace(go.Scatter(name='고3', x=q_labels, y=part_w2, mode='lines+markers',
                                  line=dict(color='#EF9A9A', width=2.5, dash='dot'), marker=dict(size=9)))
        for i,(x_val,d) in enumerate(zip(q_labels,[w2-w1 for w1,w2 in zip(part_w1,part_w2)])):
            fig3.add_annotation(x=x_val, y=(part_w1[i]+part_w2[i])/2,
                                text=f'{d:+.1f}%p', showarrow=False,
                                font=dict(size=10, color='#555', family='Noto Sans KR'))
        fig3.update_layout(yaxis_title='사교육 참여율(%)')
        styled_fig(fig3, "③ 소득분위별 사교육 참여율 변화")
        st.plotly_chart(fig3, use_container_width=True)
        st.markdown('<div class="insight-box">💡 Q1이 가장 크게 이탈. 고3 진입이 교육 포기의 신호.</div>', unsafe_allow_html=True)

    with col4:
        fig4 = go.Figure()
        fig4.add_trace(go.Bar(name='고2', x=q_labels, y=we_w1,
                              marker_color='#F5CBA7', text=[f'{v:.1f}h' for v in we_w1], textposition='outside'))
        fig4.add_trace(go.Bar(name='고3', x=q_labels, y=we_w2,
                              marker_color='#D35400', text=[f'{v:.1f}h' for v in we_w2], textposition='outside'))
        fig4.update_layout(barmode='group', yaxis_title='주말 자습(시간/주)')
        styled_fig(fig4, "④ 소득분위별 주말 자습시간 변화")
        st.plotly_chart(fig4, use_container_width=True)
        ratio_txt = f"{we_w1[4]/we_w1[0]:.1f}" if we_w1[0] > 0 else "N/A"
        st.markdown(f'<div class="insight-box">💡 Q5 주말 자습은 Q1의 <b>{ratio_txt}배</b>. 방학·주말이 격차를 벌립니다.</div>', unsafe_allow_html=True)

    # 차트 5+6
    col5, col6 = st.columns(2)
    with col5:
        # 8년 후 취업/소득 (실제 데이터 or 추정치)
        has_income = 'monthly_income' in df.columns
        if has_income:
            income_by_q = df.groupby('income_q')['monthly_income'].median().reindex(['Q1','Q2','Q3','Q4','Q5'])
            y_vals = income_by_q.fillna(0).tolist()
            title_str = "⑤ 소득분위별 현재 월평균 소득 (실제 데이터)"
        else:
            y_vals = [200, 240, 280, 330, 410]
            title_str = "⑤ 소득분위별 현재 월평균 소득 (추정)"
        fig5 = go.Figure(go.Bar(
            x=q_labels, y=y_vals,
            marker_color=['#EF9A9A','#FFCC80','#C8E6C9','#81D4FA','#5C6BC0'],
            text=[f'{int(v)}만' for v in y_vals], textposition='outside'
        ))
        fig5.update_layout(yaxis_title='월평균 소득(만원)')
        styled_fig(fig5, title_str)
        st.plotly_chart(fig5, use_container_width=True)
        st.markdown('<div class="insight-box">💡 고2 때 사교육 격차가 8년 뒤 소득 격차로 이어집니다.</div>', unsafe_allow_html=True)

    with col6:
        if 'hakwon_count' in df.columns and 'sido' in df.columns:
            sido_hkw = df.groupby('sido')['hakwon_count'].first().reset_index().sort_values('hakwon_count', ascending=True)
            fig6 = go.Figure(go.Bar(
                x=sido_hkw['hakwon_count'], y=sido_hkw['sido'], orientation='h',
                marker=dict(color=sido_hkw['hakwon_count'], colorscale='Blues', showscale=False),
                text=[f'{int(v):,}개' for v in sido_hkw['hakwon_count']], textposition='outside'
            ))
            fig6.update_layout(xaxis_title='학원 수', height=400, margin=dict(l=60,r=60,t=50,b=30))
            styled_fig(fig6, "⑥ 시도별 학원 수 (사교육 인프라 격차)")
            st.plotly_chart(fig6, use_container_width=True)
            st.markdown('<div class="insight-box">💡 경기·서울 학원 인프라는 농어촌의 수십 배. 지역 자체가 기회 불평등.</div>', unsafe_allow_html=True)

    st.markdown("---")
    st.subheader("📌 핵심 발견 요약")
    c1, c2, c3 = st.columns(3)
    c1.error("**사교육 포기 패턴**\n\nQ1 학생은 고3 전환 시 사교육비 28만→0원. 방학이 격차 확대의 결정적 시점.")
    c2.warning("**자습 증가폭 불평등**\n\nQ5는 Q1보다 2배 많이 자습 증가. 사교육 없어도 구조가 있는 집이 유리.")
    c3.info("**8년 후 소득까지 추적**\n\n고2 때 자습을 늘린 그룹은 사회초년생 시절 소득도 높게 나타납니다.")

# ══════════════════════════════════════════════════
# TAB 2: 쌍둥이 찾기 (8년 성장 추적 포함)
# ══════════════════════════════════════════════════
with tab2:
    st.header("🔍 나의 교육 쌍둥이 찾기")
    st.write("너와 비슷했던 선배 **9,157명** 중 가장 닮은 **50명**의 **8년 성장 스토리**를 보여드립니다")

    col_l, col_r = st.columns(2)
    with col_l:
        income_sel = st.selectbox("가구 소득대", INCOME_LABELS, index=1)
        region_sel = st.selectbox("지역", REGION_VALS,
                                  index=REGION_VALS.index('대전') if '대전' in REGION_VALS else 0)
        stype_sel  = st.selectbox("학교유형", STYPE_VALS, index=0)
    with col_r:
        study_wd = st.slider("주중 자습시간 (시간/주)", 0, 20, 2)
        study_we = st.slider("주말 자습시간 (시간/주)", 0, 20, 1)
        priv_yn  = st.radio("사교육 받고 있나요?", ["예", "아니오"])

    income_q = INCOME_MAP_REV[income_sel]

    st.markdown("---")
    if st.button("🔍 쌍둥이 찾기", type="primary", use_container_width=True):
        with st.spinner("선배 데이터 매칭 중..."):
            twins = find_twins(income_q, region_sel, stype_sel, study_wd, study_we, priv_yn)

        avg_sim  = twins['similarity'].mean()
        increased     = twins[twins['study_change'] > 0]
        not_increased = twins[twins['study_change'] <= 0]

        st.markdown(f"""<div class="twin-card">
        ✅ <b>{len(twins)}명의 쌍둥이 선배</b>를 찾았습니다! 평균 유사도: <b>{avg_sim:.3f}</b>
        </div>""", unsafe_allow_html=True)

        # ── 고2 프로필 ──
        st.markdown('<div class="section-header">📋 쌍둥이 선배 고2 프로필</div>', unsafe_allow_html=True)
        p1, p2, p3, p4 = st.columns(4)
        p1.metric("주요 소득분위", twins['income_q'].mode()[0] if len(twins) > 0 else "-")
        p2.metric("평균 주중 자습", f"{safe_mean(twins['study_wd_w1']):.1f}h/주")
        p3.metric("사교육 참여율", f"{(twins['priv_yn_w1']==1).mean()*100:.0f}%")
        p4.metric("평균 사교육비", f"{safe_mean(twins['priv_cost_w1']):.0f}만원")

        # ── 8년 타임라인 ──
        st.markdown('<div class="section-header">📈 8년 성장 타임라인 — 자습 늘린 그룹 vs 안 늘린 그룹</div>', unsafe_allow_html=True)

        # 공통 데이터
        inc_wd1 = safe_mean(increased['study_wd_w1'])
        inc_wd2 = safe_mean(increased['study_wd_w2'])
        ninc_wd1 = safe_mean(not_increased['study_wd_w1'])
        ninc_wd2 = safe_mean(not_increased['study_wd_w2'])

        # 대학 진학 트랙 (있을 경우)
        has_track   = 'univ_track' in twins.columns
        has_income  = 'monthly_income' in twins.columns
        has_emp     = 'is_employed' in twins.columns

        # 자습 변화 차트
        c_left, c_right = st.columns(2)
        with c_left:
            fig_t1 = go.Figure([
                go.Bar(name=f'자습 늘린 선배({len(increased)}명)',
                       x=['고2 자습','고3 자습'], y=[inc_wd1, inc_wd2],
                       marker_color='#1565C0',
                       text=[f'{inc_wd1:.1f}h',f'{inc_wd2:.1f}h'], textposition='outside'),
                go.Bar(name=f'안 늘린 선배({len(not_increased)}명)',
                       x=['고2 자습','고3 자습'], y=[ninc_wd1, ninc_wd2],
                       marker_color='#E53935',
                       text=[f'{ninc_wd1:.1f}h',f'{ninc_wd2:.1f}h'], textposition='outside'),
            ])
            fig_t1.update_layout(barmode='group', yaxis_title='자습시간(h/주)',
                                  font=FONT, plot_bgcolor='rgba(0,0,0,0)',
                                  paper_bgcolor='rgba(0,0,0,0)',
                                  legend=dict(orientation='h',y=-0.3,xanchor='center',x=0.5))
            styled_fig(fig_t1, "고2→고3 자습시간 변화")
            st.plotly_chart(fig_t1, use_container_width=True)

        with c_right:
            inc_pc1  = safe_mean(increased['priv_cost_w1'])
            inc_pc2  = safe_mean(increased['priv_cost_w2'])
            ninc_pc1 = safe_mean(not_increased['priv_cost_w1'])
            ninc_pc2 = safe_mean(not_increased['priv_cost_w2'])
            fig_t2 = go.Figure([
                go.Bar(name=f'자습 늘린 선배({len(increased)}명)',
                       x=['고2 사교육비','고3 사교육비'], y=[inc_pc1, inc_pc2],
                       marker_color='#1565C0',
                       text=[f'{inc_pc1:.0f}만',f'{inc_pc2:.0f}만'], textposition='outside'),
                go.Bar(name=f'안 늘린 선배({len(not_increased)}명)',
                       x=['고2 사교육비','고3 사교육비'], y=[ninc_pc1, ninc_pc2],
                       marker_color='#E53935',
                       text=[f'{ninc_pc1:.0f}만',f'{ninc_pc2:.0f}만'], textposition='outside'),
            ])
            fig_t2.update_layout(barmode='group', yaxis_title='사교육비(만원/월)',
                                  font=FONT, plot_bgcolor='rgba(0,0,0,0)',
                                  paper_bgcolor='rgba(0,0,0,0)',
                                  legend=dict(orientation='h',y=-0.3,xanchor='center',x=0.5))
            styled_fig(fig_t2, "고2→고3 사교육비 변화")
            st.plotly_chart(fig_t2, use_container_width=True)

        # ── 대학 진학 트랙 ──
        if has_track:
            st.markdown('<div class="section-header">🎓 대학 진학 경로 (3차년도)</div>', unsafe_allow_html=True)
            tr1, tr2 = st.columns(2)
            with tr1:
                inc_track = increased['univ_track'].value_counts() if len(increased) > 0 else pd.Series()
                if len(inc_track) > 0:
                    fig_tr1 = go.Figure(go.Pie(
                        labels=inc_track.index, values=inc_track.values,
                        marker_colors=['#1565C0','#42A5F5','#90CAF9','#BBDEFB'],
                        hole=0.4, textinfo='label+percent'
                    ))
                    fig_tr1.update_layout(font=FONT, paper_bgcolor='rgba(0,0,0,0)',
                                          title=f'자습 늘린 그룹 ({len(increased)}명)',
                                          margin=dict(t=40,b=0,l=0,r=0))
                    st.plotly_chart(fig_tr1, use_container_width=True)
            with tr2:
                ninc_track = not_increased['univ_track'].value_counts() if len(not_increased) > 0 else pd.Series()
                if len(ninc_track) > 0:
                    fig_tr2 = go.Figure(go.Pie(
                        labels=ninc_track.index, values=ninc_track.values,
                        marker_colors=['#E53935','#EF9A9A','#FFCDD2','#FFEBEE'],
                        hole=0.4, textinfo='label+percent'
                    ))
                    fig_tr2.update_layout(font=FONT, paper_bgcolor='rgba(0,0,0,0)',
                                          title=f'자습 안 늘린 그룹 ({len(not_increased)}명)',
                                          margin=dict(t=40,b=0,l=0,r=0))
                    st.plotly_chart(fig_tr2, use_container_width=True)

        # ── 8년 후 취업/소득 ──
        if has_income or has_emp:
            st.markdown('<div class="section-header">💼 8년 후 현재 (7~8차년도)</div>', unsafe_allow_html=True)
            r1, r2, r3, r4 = st.columns(4)

            if has_emp:
                inc_emp  = increased['is_employed'].mean()*100 if len(increased) > 0 else float('nan')
                ninc_emp = not_increased['is_employed'].mean()*100 if len(not_increased) > 0 else float('nan')
                r1.metric("자습 늘린 그룹 취업률", f"{inc_emp:.0f}%" if not np.isnan(inc_emp) else "-")
                r2.metric("자습 안 늘린 그룹 취업률", f"{ninc_emp:.0f}%" if not np.isnan(ninc_emp) else "-")

            if has_income:
                inc_inc  = safe_mean(increased['monthly_income'].dropna()) if 'monthly_income' in increased else 0
                ninc_inc = safe_mean(not_increased['monthly_income'].dropna()) if 'monthly_income' in not_increased else 0
                r3.metric("자습 늘린 그룹 평균 월소득", f"{inc_inc:.0f}만원" if inc_inc > 0 else "-")
                r4.metric("자습 안 늘린 그룹 평균 월소득", f"{ninc_inc:.0f}만원" if ninc_inc > 0 else "-")

                # 소득 분포 시각화
                if inc_inc > 0 or ninc_inc > 0:
                    fig_inc = go.Figure([
                        go.Bar(name=f'자습 늘린 선배', x=['현재 월소득'], y=[inc_inc],
                               marker_color='#1565C0', text=[f'{inc_inc:.0f}만'], textposition='outside'),
                        go.Bar(name=f'자습 안 늘린 선배', x=['현재 월소득'], y=[ninc_inc],
                               marker_color='#E53935', text=[f'{ninc_inc:.0f}만'], textposition='outside'),
                    ])
                    fig_inc.update_layout(barmode='group', yaxis_title='월평균 소득(만원)',
                                          font=FONT, plot_bgcolor='rgba(0,0,0,0)',
                                          paper_bgcolor='rgba(0,0,0,0)',
                                          legend=dict(orientation='h',y=-0.3,xanchor='center',x=0.5))
                    styled_fig(fig_inc, "8년 후 현재 월평균 소득 비교")
                    st.plotly_chart(fig_inc, use_container_width=True)

        # ── 인사이트 & 연결 ──
        n_more = len(increased)
        ratio  = n_more / len(twins) * 100 if len(twins) > 0 else 0
        diff   = inc_wd2 - study_wd
        st.info(
            f"💡 너와 비슷한 선배 중 **{ratio:.0f}%({n_more}명)**가 고3에 자습을 늘렸어요.\n\n"
            f"지금 주 **{max(0,diff):.1f}시간만 더** 공부하면 '자습 늘린' 선배 그룹에 합류 가능합니다!"
        )
        st.session_state['twin_insight'] = make_twin_insight(twins)
        st.session_state['twin_income']  = income_sel
        st.session_state['twin_region']  = region_sel
        st.success("📅 위 결과를 바탕으로 AI 학습 플래너를 만들어 드릴 수 있어요 → **[📅 학습 플래너]** 탭으로 이동하세요!")

# ══════════════════════════════════════════════════
# TAB 3: 교사 리포트
# ══════════════════════════════════════════════════
DEMO_REPORT = """## 📄 방학 격차 리스크 분석 리포트 (데모)

### 1. 리스크 진단
현재 반 30명 기준, 하위 소득(Q1~Q2) 비율 30% 적용 시 **약 9명**이 방학 중 학력 하락 위험군으로 추정됩니다. KEEP 8년 추적 데이터에 따르면, 고3 전환 시 자습을 늘리지 못한 그룹은 대학 진학률과 사회초년생 소득 모두 낮게 나타납니다.

### 2. 위험 신호 체크리스트
1. ☐ 방학 중 학원 등록 계획을 묻자 "아직 모른다"고 답하는 학생
2. ☐ 주말·공휴일 교내 자습실 이용 이력이 없는 학생
3. ☐ 최근 2개월 수행평가 제출 지연 또는 완성도 하락 학생
4. ☐ 학부모 상담 연락이 안 되거나 가정 내 학습 지도가 어려운 학생
5. ☐ "어차피 안 돼요"라는 자포자기형 발언이 늘어난 학생

### 3. 개입 전략
**전략 ①: 방학 전 1:1 진로 상담** — 구체적 시간 블록 지정 계획표 함께 작성
**전략 ②: 무료 자습 공간 안내** — 지역 학생지원센터 연계
**전략 ③: 또래 학습 그룹 구성** — 위험군 학생과 자기주도학습 강한 학생 매칭

### 4. 학부모 상담 핵심 메시지
1. "방학 중 하루 2시간 구조화된 자습이 학원 1시간보다 효과적입니다."
2. "EBS 온라인 무료 강좌로 기초 보완이 충분히 가능합니다."
3. "방학 직후 첫 시험 범위를 미리 확인하고 역산 계획을 세워 주세요."

### 5. 무료 학습 자원
- **EBS 온라인클래스**: https://oc.ebsi.co.kr
- **디지털교과서**: https://www.edunet.net
- **대전시 교육청 방과후학교**: 관할 교육지원청 학생지원팀 문의
"""

def generate_report(region, n_students, q1_pct, priv_pct, region_stats):
    if not HAS_API:
        return DEMO_REPORT
    prompt = f"""아래 데이터를 바탕으로 담임교사용 "방학 격차 리스크 분석 및 개입 전략" 리포트를 한국어로 작성하세요.

[학급 정보]
- 지역: {region} / 학생 수: {n_students}명 / 하위소득 비율: {q1_pct}% / 사교육 참여율: {priv_pct}%

[KEEP 8년 추적 데이터 기반 {region} 지역 분석]
- 저소득(Q1) 학생 비율: {region_stats['q1_rate']:.1f}%
- 지역 학원 수: {region_stats['hakwon_count']:,}개
- 지역 평균 사교육비: {region_stats['kosis_cost']:.1f}만원
- Q1 학생 사교육비 변화: 28만원 → 0원 (완전 포기)
- Q1 자습 증가폭: +1시간 (Q5는 +2시간)
- 고3에 자습 늘린 그룹: 취업률·소득 모두 안 늘린 그룹 대비 높음

[구성 순서]
1. 리스크 진단 (위험 학생 수 추정)
2. 위험 신호 체크리스트 5가지
3. 개입 전략 3가지 (구체적 실행 방법+타이밍)
4. 학부모 상담 핵심 메시지 3가지
5. {region} 지역 무료 학습 자원 목록

교사가 바로 실행할 수 있도록 구체적으로 작성하세요."""
    resp = client.messages.create(model="claude-sonnet-4-20250514", max_tokens=2000,
                                   messages=[{"role":"user","content":prompt}])
    return resp.content[0].text

with tab3:
    st.header("📝 교사용 방학 격차 리포트")
    st.caption("KEEP 8년 추적 데이터 + Claude AI가 담임교사용 맞춤 리포트를 생성합니다")
    if not HAS_API:
        st.info("ℹ️ API 키가 없어 데모 리포트가 표시됩니다.")

    c1, c2 = st.columns(2)
    with c1:
        t3_region = st.selectbox("지역", REGION_VALS, key="t3_region",
                                  index=REGION_VALS.index('대전') if '대전' in REGION_VALS else 0)
        n_students = st.slider("학생 수", 10, 40, 30, key="t3_ns")
    with c2:
        q1_pct   = st.slider("하위 소득 비율 추정 (%)", 0, 100, 30, key="t3_q1")
        priv_pct = st.slider("사교육 참여 비율 추정 (%)", 0, 100, 50, key="t3_priv")

    if st.button("📝 리포트 생성하기", type="primary", use_container_width=True, key="btn_report"):
        with st.spinner("AI가 리포트를 작성 중입니다..."):
            rstats = get_region_stats(t3_region)
            report = generate_report(t3_region, n_students, q1_pct, priv_pct, rstats)
        st.markdown("---")
        rc1, rc2, rc3 = st.columns(3)
        rc1.metric(f"{t3_region} Q1 학생 비율", f"{rstats['q1_rate']:.1f}%")
        rc2.metric(f"{t3_region} 학원 수", f"{rstats['hakwon_count']:,}개")
        rc3.metric(f"{t3_region} 평균 사교육비", f"{rstats['kosis_cost']:.1f}만원")
        st.markdown("---")
        st.markdown(report)
        st.download_button("📥 다운로드", report, f"{t3_region}_방학격차리포트.txt",
                            mime="text/plain", use_container_width=True)

# ══════════════════════════════════════════════════
# TAB 4: AI 학습 플래너
# ══════════════════════════════════════════════════
DEMO_PLAN = """## 📅 AI 맞춤 방학 학습 플래너 (데모)

### 전체 4주 개요
| 주차 | 테마 | 목표 |
|------|------|------|
| 1주 | 기초 다지기 | 이전 학기 취약 단원 재정리 |
| 2주 | 개념 확장 | 새 학기 예습 + EBS 강의 활용 |
| 3주 | 문제 적용 | 기출문제 풀이 패턴 익히기 |
| 4주 | 실전 점검 | 모의고사 풀이 + 오답 정리 |

### 1주차 상세 일간 계획
| 시간 | 활동 |
|------|------|
| 09:00–10:30 | 국어 — EBS 수능특강 독서 지문 2개 |
| 10:45–12:15 | 수학 — 이전 학기 오답 노트 복습 |
| 13:15–14:45 | 영어 — EBS 수능완성 독해 2지문 |
| 15:00–16:00 | 선택 과목 자유 학습 |

### 추천 무료 자원
- **EBS 수능특강**: https://www.ebsi.co.kr
- **디지털교과서**: https://www.edunet.net

### 주간 자기 점검 체크리스트
- ☐ 이번 주 계획한 강의를 모두 수강했다
- ☐ 오답 노트를 작성하고 재풀이했다
- ☐ 하루 최소 4시간 집중 학습을 지켰다
- ☐ SNS·게임 사용을 2시간 이내로 줄였다
- ☐ 다음 주 계획을 미리 세워 두었다

### 동기 유지 팁
1. **'2시간 원칙'**: 하루 2시간만 집중하면 이미 쌍둥이 선배 상위 그룹 수준입니다.
2. **가시화**: 완료한 강의마다 체크표를 만들어 성취감을 느끼세요.
3. **또래 스터디**: 친구 1명과 매일 15분 공부 인증을 주고받으면 완주율이 3배 높아집니다.
"""

def generate_study_plan(weeks, hours, subjects, level, has_private, goal, twin_insight):
    if not HAS_API:
        return DEMO_PLAN
    prompt = f"""당신은 자기주도학습 전문 코치입니다.

[학생 정보]
- 방학 기간: {weeks}주 / 하루 가용 학습시간: {hours}시간
- 중점 과목: {', '.join(subjects) if subjects else '미지정'}
- 현재 수준: {level} / 사교육: {has_private} / 목표: {goal or '미입력'}

[KEEP 8년 추적 데이터 인사이트]
{twin_insight}

[작성 규칙]
1. 전체 기간 개요: 주차별 목표·테마 (표 형식)
2. 1주차 상세 일간 계획: 월~일 시간표
3. 과목별 추천 무료 학습 자원 (EBS, edunet.net 등 URL 포함)
4. 주간 자기 점검 체크리스트 (5문항)
5. 동기 유지 팁 3가지

현실적이고 지속 가능한 계획을 만들어주세요."""
    resp = client.messages.create(model="claude-sonnet-4-20250514", max_tokens=2000,
                                   messages=[{"role":"user","content":prompt}])
    return resp.content[0].text

with tab4:
    st.header("📅 AI 방학 학습 플래너")
    st.write("사교육 없이도 공부 구조를 만들어드립니다")
    if not HAS_API:
        st.info("ℹ️ API 키가 없어 데모 플래너가 표시됩니다.")
    if 'twin_insight' in st.session_state:
        st.success("✅ 쌍둥이 탭 분석 결과가 자동으로 반영됩니다!")

    pc1, pc2 = st.columns(2)
    with pc1:
        weeks    = st.selectbox("방학 기간 (주)", [2,3,4,5,6], index=2, key="t4_weeks")
        hours    = st.slider("하루 가용 학습시간", 1, 10, 4, key="t4_hours")
        subjects = st.multiselect("중점 과목", ["국어","수학","영어","사회","과학","한국사"], key="t4_subj")
    with pc2:
        level       = st.selectbox("현재 수준", ["기초(4~5등급)","중위권(3등급)","상위권(1~2등급)"], key="t4_level")
        has_private = st.radio("사교육 받고 있나요?", ["없음","있음"], key="t4_priv")
        goal        = st.text_input("목표", placeholder="예: 수학 3등급 → 2등급", key="t4_goal")

    if st.button("📅 학습 계획 생성", type="primary", use_container_width=True, key="btn_plan"):
        default_insight = """KEEP 8년 추적 데이터:
- 자습 늘린 그룹(35명): 주 1.4h → 7.9h, 현재 취업률·소득 높음
- 자습 안 늘린 그룹(13명): 주 1.6h → 1.2h로 오히려 감소
- 권장: 주 2~3시간 증가가 현실적이고 효과적"""
        twin_insight = st.session_state.get('twin_insight', default_insight)

        with st.spinner("AI가 맞춤 학습 계획을 만들고 있습니다..."):
            plan = generate_study_plan(weeks, hours, subjects, level, has_private, goal, twin_insight)
        st.markdown("---")
        st.markdown(plan)
        st.download_button("📥 학습 계획 다운로드", plan, "방학_학습계획.txt",
                            mime="text/plain", use_container_width=True)

st.markdown("---")
st.markdown("<div style='text-align:center;color:#9e9e9e;font-size:0.8rem;'>VacaBridge | KEEP II 8년 종단 데이터 기반 | Powered by Claude AI</div>", unsafe_allow_html=True)
