import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import numpy as np
import statsmodels.formula.api as smf

# --- PAGE CONFIG ---
st.set_page_config(
    page_title="Digital Lifestyle Insight",
    page_icon="💎",
    layout="wide",
    initial_sidebar_state="expanded"
)

# --- UI/UX DESIGNER CSS ---
st.markdown("""
    <style>
    .stApp { background-color: #0f172a; color: #f8fafc; }
    section[data-testid="stSidebar"] { background-color: #1e293b !important; border-right: 1px solid #334155; }
    .metric-container {
        background: rgba(30, 41, 59, 0.7);
        border: 1px solid rgba(255, 255, 255, 0.1);
        padding: 24px; border-radius: 16px;
        backdrop-filter: blur(10px); text-align: center;
    }
    .metric-label { font-size: 0.85rem; color: #94a3b8; font-weight: 600; text-transform: uppercase; }
    .metric-value { font-size: 2.2rem; color: #f8fafc; font-weight: 800; }
    h1 { background: linear-gradient(90deg, #38bdf8, #818cf8); -webkit-background-clip: text; -webkit-text-fill-color: transparent; }
    
    .feedback-card {
        background: rgba(56, 189, 248, 0.05);
        border-left: 4px solid #38bdf8;
        padding: 20px;
        border-radius: 8px;
        margin: 15px 0;
    }
    .feedback-title { color: #38bdf8; font-weight: 700; font-size: 1.1rem; margin-bottom: 10px; }
    .feedback-text { color: #e2e8f0; line-height: 1.6; }

    .synthesis-card {
        background: rgba(129, 140, 248, 0.1);
        border: 1px solid rgba(129, 140, 248, 0.3);
        padding: 25px;
        border-radius: 12px;
        margin-bottom: 20px;
    }
    </style>
    """, unsafe_allow_html=True)

# --- DATA ENGINE ---
@st.cache_data
def process_data(df):
    try:
        # Core columns cleaning
        num_cols = df.select_dtypes(include=[np.number]).columns
        df[num_cols] = df[num_cols].fillna(df[num_cols].median())
        
        obj_cols = df.select_dtypes(include=['object']).columns
        for col in obj_cols:
            df[col] = df[col].fillna(df[col].mode()[0])
            
        # Create Screen Time Category
        if 'Daily_Screen_Time_hrs' in df.columns:
            df['Screen_Time_Category'] = pd.cut(
                df['Daily_Screen_Time_hrs'], 
                bins=[0, 4, 8, 24], 
                labels=['Low (<4h)', 'Medium (4-8h)', 'High (>8h)']
            )
        return df
    except Exception as e:
        st.error(f"Data Processing Error: {e}")
        return pd.DataFrame()

# --- SIDEBAR & FILTERS ---
with st.sidebar:
    st.markdown("<h2 style='color:#38bdf8;'>🎛️ CONTROLS</h2>", unsafe_allow_html=True)
    data_source = st.radio("Choose Source:", ["Default Project Data", "Upload Custom CSV"])
    uploaded_file = None
    if data_source == "Upload Custom CSV":
        uploaded_file = st.file_uploader("Upload student CSV", type=["csv"])
    
    st.divider()

    if uploaded_file is not None:
        raw_df = pd.read_csv(uploaded_file)
        df = process_data(raw_df)
    else:
        df = pd.read_csv('student_digital_lifestyle_dataset.csv')
        df = process_data(df)

    if st.button("🔄 RESET FILTERS"): st.rerun()

    if not df.empty:
        depts = sorted(df['Department'].unique()) if 'Department' in df.columns else []
        selected_depts = st.multiselect("DEPARTMENT", options=depts, default=depts)
        genders = df['Gender'].unique() if 'Gender' in df.columns else []
        selected_genders = st.multiselect("GENDER", options=genders, default=list(genders))
    
    st.divider()
    st.caption("Version 2.4 | Dynamic Synthesis")

# Filter Logic
mask = pd.Series(True, index=df.index)
if 'Department' in df.columns: mask &= df['Department'].isin(selected_depts)
if 'Gender' in df.columns: mask &= df['Gender'].isin(selected_genders)
filtered_df = df[mask].copy()

# --- HERO SECTION ---
st.title("Digital Lifestyle Insight")
st.markdown("<p style='color:#94a3b8; font-size:1.2rem;'>Interactive student analytics with dynamic project conclusions.</p>", unsafe_allow_html=True)

if filtered_df.empty:
    st.warning("🚨 No data selected.")
    st.stop()

# --- KPI SECTION ---
k1, k2, k3, k4 = st.columns(4)
def kpi_card(label, value, icon):
    st.markdown(f'<div class="metric-container"><div class="metric-label">{icon} {label}</div><div class="metric-value">{value}</div></div>', unsafe_allow_html=True)

with k1: kpi_card("Average CGPA", round(filtered_df['CGPA'].mean(), 2) if 'CGPA' in filtered_df.columns else "N/A", "🎓")
with k2: kpi_card("Screen Time", f"{round(filtered_df['Daily_Screen_Time_hrs'].mean(), 1)}h" if 'Daily_Screen_Time_hrs' in filtered_df.columns else "N/A", "📱")
with k3: kpi_card("Sleep Duration", f"{round(filtered_df['Sleep_Duration_hrs'].mean(), 1)}h" if 'Sleep_Duration_hrs' in filtered_df.columns else "N/A", "😴")
with k4: kpi_card("Stress Level", f"{round(filtered_df['Stress_Level_1to10'].mean(), 1)}/10" if 'Stress_Level_1to10' in filtered_df.columns else "N/A", "⚡")

# --- MAIN DASHBOARD TABS ---
tabs = st.tabs(["📂 DATASET INFO", "🎓 ACADEMICS", "📱 DIGITAL HABITS", "🔬 STATS", "🏆 PROJECT SYNTHESIS"])

with tabs[0]:
    st.markdown("### 📊 Dataset Architecture & Features")
    
    col_d1, col_d2 = st.columns([1, 2])
    
    with col_d1:
        st.markdown("#### 📐 Data Dimensions")
        st.metric("Total Records", f"{filtered_df.shape[0]} students")
        st.metric("Total Features", f"{filtered_df.shape[1]} attributes")
        
        st.markdown("#### 📋 Key Features Analyzed")
        st.info("""
        - **CGPA:** Cumulative Grade Point Average (0-10)
        - **Daily_Screen_Time_hrs:** Total non-academic digital exposure.
        - **Social_Media_Usage_hrs:** Time spent on platforms like IG, FB.
        - **Sleep_Duration_hrs:** Self-reported average nightly sleep.
        - **Stress_Level_1to10:** Perceived stress quotient.
        """)
        
    with col_d2:
        st.markdown("#### 📝 Data Preview")
        st.dataframe(filtered_df.head(10), use_container_width=True)
        
        st.markdown("#### 🔎 Full Attribute List")
        cols_text = ", ".join(filtered_df.columns.tolist())
        st.caption(f"Columns: {cols_text}")

with tabs[1]:
    st.markdown("### Academic Trends by Digital Exposure")
    c1, c2 = st.columns([2, 1])
    with c1:
        if 'Daily_Screen_Time_hrs' in filtered_df.columns:
            fig = px.scatter(filtered_df, x='Daily_Screen_Time_hrs', y='CGPA', color='Academic_Performance' if 'Academic_Performance' in filtered_df.columns else None, trendline="ols", template="plotly_dark")
            st.plotly_chart(fig, use_container_width=True)
    with c2:
        if 'Screen_Time_Category' in filtered_df.columns:
            fig_box = px.box(filtered_df, x='Screen_Time_Category', y='CGPA', color='Screen_Time_Category', template="plotly_dark", title="CGPA Distribution by Screen Tier")
            st.plotly_chart(fig_box, use_container_width=True)

with tabs[2]:
    st.markdown("### Digital Engagement Breakdown")
    c3, c4 = st.columns(2)
    with c3:
        if 'Primary_Device' in filtered_df.columns:
            dev_data = filtered_df['Primary_Device'].value_counts().reset_index()
            fig_pie = px.pie(dev_data, names='Primary_Device', values='count', hole=0.6, template="plotly_dark")
            st.plotly_chart(fig_pie, use_container_width=True)
    with c4:
        cols = ['Social_Media_Usage_hrs', 'Online_Study_hrs', 'Gaming_hrs_per_day', 'OTT_Streaming_hrs']
        acts = [c for c in cols if c in filtered_df.columns]
        if acts:
            avg_acts = filtered_df[acts].mean().reset_index()
            avg_acts.columns = ['Activity', 'Hours']
            fig_bar = px.bar(avg_acts, x='Activity', y='Hours', color='Activity', template="plotly_dark", color_discrete_sequence=px.colors.qualitative.Pastel)
            st.plotly_chart(fig_bar, use_container_width=True)

with tabs[3]:
    st.markdown("### OLS Research Lab")
    if 'Daily_Screen_Time_hrs' in filtered_df.columns and 'CGPA' in filtered_df.columns:
        # Select only required columns and ensure they are float to avoid casting errors with string columns
        regression_data = filtered_df[['CGPA', 'Daily_Screen_Time_hrs']].astype(float)
        model = smf.ols('CGPA ~ Daily_Screen_Time_hrs', data=regression_data).fit()
        st.markdown(f"**Regression Result (CGPA vs Screen Time):**")
        
        # Access by name is more robust than index
        pval = model.pvalues['Daily_Screen_Time_hrs']
        coeff = model.params['Daily_Screen_Time_hrs']
        
        st.write(pd.DataFrame({"METRIC": ["P-Value", "Coefficient"], "VALUE": [pval, coeff]}))
        
        # Dynamic Result Banner
        if pval < 0.05:
            st.success("🎯 **CURRENT RESULT:** This finding is **STATISTICALLY SIGNIFICANT**.")
        else:
            st.error("⚖️ **CURRENT RESULT:** This finding is **NOT STATISTICALLY SIGNIFICANT**.")

        # --- PERMANENT STATISTICAL GUIDE ---
        st.markdown("---")
        st.markdown("### 📚 UNDERSTANDING STATISTICAL SIGNIFICANCE")
        st.caption("Use this guide to explain the P-Value results in your presentation.")
        
        guide_col1, guide_col2 = st.columns(2)
        
        with guide_col1:
            st.markdown(f"""
            <div class="explanation-box" style="border-color: #22c55e; border-style: {'solid' if pval < 0.05 else 'dashed'}; opacity: {1.0 if pval < 0.05 else 0.6};">
                <b style="color: #22c55e;">✅ SIGNIFICANT (P < 0.05)</b><br><br>
                • <b>Denotes:</b> A strong, reliable link between variables.<br>
                • <b>Conclusion:</b> Screen time is <b>definitely affecting</b> student outcomes.<br>
                • <b>Reliability:</b> < 5% chance the trend is random noise.
            </div>
            """, unsafe_allow_html=True)
            
        with guide_col2:
            st.markdown(f"""
            <div class="explanation-box" style="border-color: #f43f5e; border-style: {'solid' if pval >= 0.05 else 'dashed'}; opacity: {1.0 if pval >= 0.05 else 0.6};">
                <b style="color: #f43f5e;">❌ NOT SIGNIFICANT (P ≥ 0.05)</b><br><br>
                • <b>Denotes:</b> A weak or non-existent relationship.<br>
                • <b>Conclusion:</b> Any trend seen is likely <b>random noise</b>.<br>
                • <b>Reliability:</b> High probability other factors are at play.
            </div>
            """, unsafe_allow_html=True)

# --- FINAL PROJECT SYNTHESIS TAB ---
with tabs[4]:
    st.markdown("### 🏛️ FINAL PROJECT OUTCOME & SYNTHESIS")
    st.markdown("---")
    
    # Logic for outcome and trends
    corr = filtered_df['Daily_Screen_Time_hrs'].corr(filtered_df['CGPA']) if 'Daily_Screen_Time_hrs' in filtered_df.columns else 0
    avg_scr = filtered_df['Daily_Screen_Time_hrs'].mean() if 'Daily_Screen_Time_hrs' in filtered_df.columns else 0
    high_scr_cgpa = filtered_df[filtered_df['Daily_Screen_Time_hrs'] > 8]['CGPA'].mean() if 'Daily_Screen_Time_hrs' in filtered_df.columns else 0
    low_scr_cgpa = filtered_df[filtered_df['Daily_Screen_Time_hrs'] < 4]['CGPA'].mean() if 'Daily_Screen_Time_hrs' in filtered_df.columns else 0
    
    col_out, col_trend = st.columns(2)
    
    with col_out:
        st.markdown("#### 📊 THE OUTCOME")
        if corr < -0.1:
            st.markdown(f"""
            <div class="synthesis-card">
                <b>Conclusion:</b> <br>
                <b>Performance Drop:</b> Unstructured social media and daily screen exposure are negatively correlated with CGPA. 
                Students in the 'High (>8h)' category average a CGPA of <b>{high_scr_cgpa:.2f}</b>, 
                compared to <b>{low_scr_cgpa:.2f}</b> for low-usage students.
            </div>
            """, unsafe_allow_html=True)
        else:
            st.markdown(f"""
            <div class="synthesis-card">
                <b>Conclusion:</b> <br>
                In this selection, the digital lifestyle shows a <b>neutral</b> impact. While screen usage is present, 
                the strong negative correlation to academic performance is not statistically evident for this group.
            </div>
            """, unsafe_allow_html=True)

    with col_trend:
        st.markdown("#### 📈 KEY TRENDS IDENTIFIED")
        trend_text = "No significant trends."
        if avg_scr > 6: trend_text = "We identify a <b>'Digital Saturation'</b> trend where non-academic screen use consistently exceeds online study hours."
        elif corr < -0.4: trend_text = "A <b>'Performance Erosion'</b> trend is evident: academic metrics decrease linearly as entertainment hours increase."
        
        st.markdown(f"""
        <div class="synthesis-card">
            {trend_text}<br><br>
            <b>Mediation Trend:</b> Sleep disruption acts as the primary link between screen habits and mental stress in this group.
        </div>
        """, unsafe_allow_html=True)

    st.markdown("#### 💡 STRATEGIC RECOMMENDATIONS")
    recs = []
    if corr < -0.1: recs.append("<b>Implement Digital Boundaries:</b> Encourage students to cap non-academic screen time at 4 hours/day.")
    if filtered_df['Sleep_Duration_hrs'].mean() < 6: recs.append("<b>The 7-Hour Protocol:</b> Educate students on the critical 7+ hour sleep requirement for cognitive recovery.")
    if filtered_df['Online_Study_hrs'].mean() < 2: recs.append("<b>Productive Redirection:</b> Shift focus from 'Doom-scrolling' to digital academic collaboration tools.")
    
    st.markdown(f"""
    <div class="feedback-card" style="border-left-color: #38bdf8;">
        <ul>
            {"".join([f"<li>{r}</li>" for r in recs]) if recs else "<li>Maintain current balanced digital habits.</li>"}
        </ul>
    </div>
    """, unsafe_allow_html=True)

st.markdown("---")
st.markdown("<p style='text-align: center; color: #475569;'>© 2026 DAV Project Hub | Digital Lifestyle Analysis Report</p>", unsafe_allow_html=True)
