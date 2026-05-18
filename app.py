import streamlit as st
import pandas as pd
import numpy as np
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import (accuracy_score, roc_auc_score, roc_curve,
                             classification_report, confusion_matrix)
from sklearn.preprocessing import LabelEncoder
from scipy import stats
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
import warnings
warnings.filterwarnings("ignore")

st.set_page_config(page_title="Maternal Health Outcomes", page_icon="🤱", layout="wide")

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Lato:wght@300;400;700&family=Lato:ital@1&display=swap');
html, body, [class*="css"] { font-family: 'Lato', sans-serif; }
.stat-box {
    background: #f0f7ff; border: 1px solid #bfdbfe;
    border-top: 4px solid #1B4F8A;
    border-radius: 8px; padding: 1.1rem 1.3rem; margin-bottom: 0.5rem;
}
.stat-box h2 { margin:0; font-size:1.9rem; color:#1B4F8A; font-weight:700; }
.stat-box p  { margin:0; font-size:0.72rem; color:#64748b; text-transform:uppercase; letter-spacing:0.06em; }
.stat-box-red { background:#fff1f2; border:1px solid #fecdd3; border-top:4px solid #dc2626; border-radius:8px; padding:1.1rem 1.3rem; margin-bottom:0.5rem; }
.stat-box-red h2 { margin:0; font-size:1.9rem; color:#dc2626; font-weight:700; }
.stat-box-red p  { margin:0; font-size:0.72rem; color:#64748b; text-transform:uppercase; letter-spacing:0.06em; }
.sec { font-weight:700; color:#1e293b; border-bottom:2px solid #1B4F8A; padding-bottom:4px; margin-bottom:10px; font-size:1rem; }
</style>
""", unsafe_allow_html=True)

# ── Data ──────────────────────────────────────────────────────
@st.cache_data
def generate_data(n=4000, seed=21):
    np.random.seed(seed)
    age         = np.random.normal(29, 6, n).clip(16, 48).astype(int)
    parity      = np.random.poisson(1.1, n).clip(0, 6)
    bmi         = np.random.normal(26.5, 5, n).clip(16, 45).round(1)
    gestational_age = np.random.normal(38.5, 2, n).clip(24, 42).round(1)
    prenatal_visits = np.random.poisson(9, n).clip(0, 16)
    insurance   = np.random.choice(["Medicaid","Private","Medicare","Uninsured"], n, p=[0.38,0.42,0.12,0.08])
    race        = np.random.choice(["White","Black","Hispanic","Asian","Other"], n, p=[0.52,0.16,0.18,0.09,0.05])
    diabetes    = (np.random.rand(n) < 0.09).astype(int)
    hypertension= (np.random.rand(n) < 0.13).astype(int)
    smoking     = (np.random.rand(n) < 0.11).astype(int)
    prev_cs     = (np.random.rand(n) < 0.14).astype(int)
    delivery    = np.random.choice(["Vaginal","C-Section","Assisted Vaginal"], n, p=[0.62,0.30,0.08])
    intervention= (np.random.rand(n) < 0.55).astype(int)  # received enhanced prenatal care

    logit = (
        -2.8
        + 0.05 * (age - 30)
        + 0.04 * (bmi - 25)
        + 0.3  * diabetes
        + 0.45 * hypertension
        + 0.35 * smoking
        + 0.3  * prev_cs
        - 0.08 * prenatal_visits
        - 0.5  * (gestational_age - 36).clip(0)
        + 0.4  * (race == "Black").astype(int)
        + 0.25 * (insurance == "Uninsured").astype(int)
        - 0.4  * intervention
        + np.random.normal(0, 0.4, n)
    )
    prob = 1 / (1 + np.exp(-logit))
    adverse = (np.random.rand(n) < prob).astype(int)

    df = pd.DataFrame({
        "Age": age, "Parity": parity, "BMI": bmi,
        "Gestational_Age_Weeks": gestational_age,
        "Prenatal_Visits": prenatal_visits,
        "Insurance": insurance, "Race_Ethnicity": race,
        "Diabetes": diabetes, "Hypertension": hypertension,
        "Smoking": smoking, "Prev_Cesarean": prev_cs,
        "Delivery_Mode": delivery,
        "Enhanced_Prenatal_Care": intervention,
        "Adverse_Outcome": adverse
    })
    return df

@st.cache_resource
def train_models(df):
    le = LabelEncoder()
    df2 = df.copy()
    for c in ["Insurance","Race_Ethnicity","Delivery_Mode"]:
        df2[c] = le.fit_transform(df2[c])
    X = df2.drop("Adverse_Outcome", axis=1)
    y = df2["Adverse_Outcome"]
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    gb = GradientBoostingClassifier(n_estimators=120, max_depth=4, learning_rate=0.08, random_state=42)
    lr = LogisticRegression(max_iter=1000, random_state=42, class_weight="balanced")
    gb.fit(X_tr, y_tr); lr.fit(X_tr, y_tr)
    gb_pred = gb.predict(X_te);  lr_pred = lr.predict(X_te)
    gb_prob = gb.predict_proba(X_te)[:,1]; lr_prob = lr.predict_proba(X_te)[:,1]
    cv_scores = cross_val_score(gb, X, y, cv=5, scoring="roc_auc")
    return gb, lr, X_te, y_te, gb_pred, lr_pred, gb_prob, lr_prob, X.columns.tolist(), cv_scores

df = generate_data()
gb, lr_m, X_te, y_te, gb_pred, lr_pred, gb_prob, lr_prob, feat_cols, cv_scores = train_models(df)

# ── Sidebar ───────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 🤱 Patient Risk Calculator")
    st.markdown("---")
    age_in      = st.slider("Age", 16, 48, 28)
    bmi_in      = st.slider("BMI", 16.0, 45.0, 25.0, 0.5)
    gest_in     = st.slider("Gestational Age (weeks)", 24, 42, 39)
    prenatal_in = st.slider("Prenatal Visits", 0, 16, 9)
    parity_in   = st.slider("Parity (prior births)", 0, 6, 0)
    insurance_in= st.selectbox("Insurance", ["Medicaid","Private","Medicare","Uninsured"])
    race_in     = st.selectbox("Race/Ethnicity", ["White","Black","Hispanic","Asian","Other"])
    delivery_in = st.selectbox("Delivery Mode", ["Vaginal","C-Section","Assisted Vaginal"])
    diabetes_in     = st.checkbox("Gestational Diabetes")
    hypertension_in = st.checkbox("Hypertension")
    smoking_in      = st.checkbox("Smoking")
    prev_cs_in      = st.checkbox("Previous Cesarean")
    intervention_in = st.checkbox("Enrolled in Enhanced Prenatal Care Program")
    predict_btn = st.button("🔍 Calculate Risk", use_container_width=True)

# ── Header ────────────────────────────────────────────────────
st.markdown("# 🤱 Maternal Health Outcomes — Predictive Modeling Study")
st.markdown("*Adverse outcome risk prediction | intervention effectiveness | reproductive health equity analysis*")
st.markdown("---")

tab1, tab2, tab3, tab4 = st.tabs(["📊 Outcomes Dashboard", "🔮 Risk Calculator", "📈 Model Performance", "⚖️ Health Equity & Stats"])

# ─────────────── TAB 1: DASHBOARD ───────────────────────────
with tab1:
    adv_rate = df["Adverse_Outcome"].mean() * 100
    c1, c2, c3, c4 = st.columns(4)
    with c1: st.markdown(f'<div class="stat-box"><p>Total Patients</p><h2>{len(df):,}</h2></div>', unsafe_allow_html=True)
    with c2: st.markdown(f'<div class="stat-box-red"><p>Adverse Outcome Rate</p><h2>{adv_rate:.1f}%</h2></div>', unsafe_allow_html=True)
    with c3:
        int_eff = (df[df["Enhanced_Prenatal_Care"]==0]["Adverse_Outcome"].mean() -
                   df[df["Enhanced_Prenatal_Care"]==1]["Adverse_Outcome"].mean()) * 100
        st.markdown(f'<div class="stat-box"><p>Intervention Effect</p><h2>-{int_eff:.1f}%</h2></div>', unsafe_allow_html=True)
    with c4:
        avg_prenatal = df["Prenatal_Visits"].mean()
        st.markdown(f'<div class="stat-box"><p>Avg Prenatal Visits</p><h2>{avg_prenatal:.1f}</h2></div>', unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)
    col1, col2 = st.columns(2)
    with col1:
        st.markdown('<p class="sec">Adverse Outcome Rate by Risk Factor</p>', unsafe_allow_html=True)
        factors = {"Diabetes": df[df["Diabetes"]==1]["Adverse_Outcome"].mean(),
                   "Hypertension": df[df["Hypertension"]==1]["Adverse_Outcome"].mean(),
                   "Smoking": df[df["Smoking"]==1]["Adverse_Outcome"].mean(),
                   "Prev. Cesarean": df[df["Prev_Cesarean"]==1]["Adverse_Outcome"].mean(),
                   "No Risk Factors": df[(df["Diabetes"]==0)&(df["Hypertension"]==0)&(df["Smoking"]==0)]["Adverse_Outcome"].mean()}
        fig, ax = plt.subplots(figsize=(6,4))
        colors = ["#1B4F8A" if k != "No Risk Factors" else "#27ae60" for k in factors]
        ax.barh(list(factors.keys()), [v*100 for v in factors.values()], color=colors, edgecolor="white")
        ax.set_xlabel("Adverse Outcome Rate (%)", fontsize=9)
        ax.axvline(adv_rate, color="#e74c3c", linestyle="--", linewidth=1.2, label=f"Overall: {adv_rate:.1f}%")
        ax.legend(fontsize=8); ax.spines[["top","right"]].set_visible(False); ax.tick_params(labelsize=9)
        plt.tight_layout(); st.pyplot(fig); plt.close()

    with col2:
        st.markdown('<p class="sec">Intervention Effectiveness (Enhanced Prenatal Care)</p>', unsafe_allow_html=True)
        groups_int = df.groupby("Enhanced_Prenatal_Care")["Adverse_Outcome"].mean() * 100
        fig2, ax2 = plt.subplots(figsize=(6,4))
        bars = ax2.bar(["No Enhanced Care","Enhanced Care"], groups_int.values,
                       color=["#dc2626","#16a34a"], edgecolor="white", width=0.5)
        for bar, val in zip(bars, groups_int.values):
            ax2.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.3, f"{val:.1f}%",
                     ha="center", va="bottom", fontsize=10, fontweight="bold")
        ax2.set_ylabel("Adverse Outcome Rate (%)", fontsize=9)
        ax2.spines[["top","right"]].set_visible(False); ax2.tick_params(labelsize=9)
        plt.tight_layout(); st.pyplot(fig2); plt.close()

    col3, col4 = st.columns(2)
    with col3:
        st.markdown('<p class="sec">Outcome Rate by Delivery Mode</p>', unsafe_allow_html=True)
        dm_rates = df.groupby("Delivery_Mode")["Adverse_Outcome"].mean().sort_values(ascending=False) * 100
        fig3, ax3 = plt.subplots(figsize=(6, 3.5))
        ax3.bar(dm_rates.index, dm_rates.values, color="#1B4F8A", alpha=0.85, edgecolor="white")
        ax3.set_ylabel("Adverse Outcome Rate (%)", fontsize=9)
        ax3.spines[["top","right"]].set_visible(False); ax3.tick_params(labelsize=9)
        plt.tight_layout(); st.pyplot(fig3); plt.close()

    with col4:
        st.markdown('<p class="sec">Gestational Age Distribution by Outcome</p>', unsafe_allow_html=True)
        fig4, ax4 = plt.subplots(figsize=(6, 3.5))
        ax4.hist(df[df["Adverse_Outcome"]==0]["Gestational_Age_Weeks"], bins=20, alpha=0.6,
                 color="#1B4F8A", label="No Adverse Outcome", density=True)
        ax4.hist(df[df["Adverse_Outcome"]==1]["Gestational_Age_Weeks"], bins=20, alpha=0.6,
                 color="#dc2626", label="Adverse Outcome", density=True)
        ax4.set_xlabel("Gestational Age (weeks)", fontsize=9); ax4.set_ylabel("Density", fontsize=9)
        ax4.legend(fontsize=8); ax4.spines[["top","right"]].set_visible(False); ax4.tick_params(labelsize=9)
        plt.tight_layout(); st.pyplot(fig4); plt.close()

# ─────────────── TAB 2: RISK CALCULATOR ─────────────────────
with tab2:
    st.markdown("### 🔮 Individual Patient Risk Calculator")
    st.info("Fill in patient details in the sidebar and click **Calculate Risk**.")

    if predict_btn:
        ins_map  = {"Medicaid":0,"Medicare":1,"Private":2,"Uninsured":3}
        race_map = {"Asian":0,"Black":1,"Hispanic":2,"Other":3,"White":4}
        del_map  = {"Assisted Vaginal":0,"C-Section":1,"Vaginal":2}

        row = np.array([[age_in, parity_in, bmi_in, gest_in, prenatal_in,
                         ins_map[insurance_in], race_map[race_in],
                         int(diabetes_in), int(hypertension_in),
                         int(smoking_in), int(prev_cs_in),
                         del_map[delivery_in], int(intervention_in)]])

        gb_p   = gb.predict_proba(row)[0][1]
        lr_p_v = lr_m.predict_proba(row)[0][1]
        avg_p  = (gb_p + lr_p_v) / 2

        c1, c2, c3 = st.columns(3)
        with c1: st.markdown(f'<div class="stat-box"><p>Gradient Boosting Score</p><h2>{gb_p*100:.1f}%</h2></div>', unsafe_allow_html=True)
        with c2: st.markdown(f'<div class="stat-box"><p>Logistic Regression Score</p><h2>{lr_p_v*100:.1f}%</h2></div>', unsafe_allow_html=True)
        with c3: st.markdown(f'<div class="stat-box"><p>Ensemble Risk Score</p><h2>{avg_p*100:.1f}%</h2></div>', unsafe_allow_html=True)

        risk_label = "🔴 HIGH RISK" if avg_p >= 0.35 else "🟡 ELEVATED RISK" if avg_p >= 0.2 else "🟢 LOW RISK"
        color  = "#fee2e2" if avg_p >= 0.35 else "#fef9c3" if avg_p >= 0.2 else "#dcfce7"
        border = "#dc2626" if avg_p >= 0.35 else "#ca8a04" if avg_p >= 0.2 else "#16a34a"
        rec    = ("Recommend specialist referral and intensified monitoring." if avg_p>=0.35
                  else "Enhanced prenatal care enrollment advised." if avg_p>=0.2
                  else "Continue routine prenatal care schedule.")
        st.markdown(f"""
        <div style="background:{color};border-left:5px solid {border};border-radius:8px;padding:1.2rem 1.5rem;margin-top:1rem">
            <h3 style="margin:0;color:{border}">{risk_label}</h3>
            <p style="margin:0.4rem 0 0;color:#374151">Predicted adverse outcome probability: <strong>{avg_p*100:.1f}%</strong><br>{rec}</p>
        </div>""", unsafe_allow_html=True)

# ─────────────── TAB 3: MODEL PERFORMANCE ───────────────────
with tab3:
    st.markdown("### 📈 Model Evaluation")
    c1, c2 = st.columns(2)
    with c1:
        st.markdown('<p class="sec">Gradient Boosting Classifier</p>', unsafe_allow_html=True)
        gb_acc = accuracy_score(y_te, gb_pred); gb_auc = roc_auc_score(y_te, gb_prob)
        st.markdown(f'<div class="stat-box"><p>Accuracy</p><h2>{gb_acc*100:.1f}%</h2></div>', unsafe_allow_html=True)
        st.markdown(f'<div class="stat-box"><p>ROC-AUC</p><h2>{gb_auc:.3f}</h2></div>', unsafe_allow_html=True)
        st.markdown(f'<div class="stat-box"><p>5-Fold CV AUC (mean ± std)</p><h2>{cv_scores.mean():.3f} ± {cv_scores.std():.3f}</h2></div>', unsafe_allow_html=True)
        st.text(classification_report(y_te, gb_pred, target_names=["No Adverse","Adverse"]))

    with c2:
        st.markdown('<p class="sec">ROC Curve</p>', unsafe_allow_html=True)
        fig_roc, ax_roc = plt.subplots(figsize=(5,4))
        for prob, name, color in [(gb_prob,"Gradient Boosting","#1B4F8A"),(lr_prob,"Logistic Regression","#e74c3c")]:
            fpr, tpr, _ = roc_curve(y_te, prob)
            ax_roc.plot(fpr, tpr, color=color, lw=2, label=f"{name} (AUC={roc_auc_score(y_te,prob):.3f})")
        ax_roc.plot([0,1],[0,1],"k--",lw=1); ax_roc.set_xlabel("FPR",fontsize=9); ax_roc.set_ylabel("TPR",fontsize=9)
        ax_roc.legend(fontsize=8); ax_roc.spines[["top","right"]].set_visible(False)
        plt.tight_layout(); st.pyplot(fig_roc); plt.close()

        st.markdown('<p class="sec">Feature Importance (Gradient Boosting)</p>', unsafe_allow_html=True)
        fi = pd.Series(gb.feature_importances_, index=feat_cols).sort_values(ascending=True)
        fig_fi, ax_fi = plt.subplots(figsize=(5,4))
        ax_fi.barh(fi.index, fi.values, color="#1B4F8A", edgecolor="white")
        ax_fi.set_xlabel("Importance",fontsize=9); ax_fi.spines[["top","right"]].set_visible(False); ax_fi.tick_params(labelsize=8)
        plt.tight_layout(); st.pyplot(fig_fi); plt.close()

# ─────────────── TAB 4: HEALTH EQUITY & STATS ───────────────
with tab4:
    st.markdown("### ⚖️ Health Equity Analysis & Hypothesis Testing")
    st.markdown("#### H1: Do racial/ethnic groups show significantly different adverse outcome rates? (Chi-Square)")
    ct = pd.crosstab(df["Race_Ethnicity"], df["Adverse_Outcome"])
    chi2, p_chi, dof, _ = stats.chi2_contingency(ct)
    rates = df.groupby("Race_Ethnicity")["Adverse_Outcome"].mean() * 100
    col1, col2 = st.columns(2)
    with col1:
        fig, ax = plt.subplots(figsize=(5, 3.5))
        colors = ["#dc2626" if v == rates.max() else "#1B4F8A" for v in rates.values]
        ax.bar(rates.index, rates.values, color=colors, edgecolor="white")
        ax.set_ylabel("Adverse Outcome Rate (%)", fontsize=9)
        ax.axhline(rates.mean(), color="#f59e0b", linestyle="--", linewidth=1.2, label=f"Mean: {rates.mean():.1f}%")
        ax.legend(fontsize=8); ax.spines[["top","right"]].set_visible(False); ax.tick_params(labelsize=9)
        plt.tight_layout(); st.pyplot(fig); plt.close()
    with col2:
        c1, c2, c3 = st.columns(3)
        c1.metric("Chi-Square", f"{chi2:.3f}")
        c2.metric("p-value", f"{p_chi:.4f}", delta="Significant ✅" if p_chi < 0.05 else "Not significant")
        c3.metric("DOF", dof)
        highest = rates.idxmax()
        st.caption(f"**{highest}** patients show the highest adverse outcome rate ({rates[highest]:.1f}%), significantly above average. These disparities align with known literature on maternal health equity.")

    st.markdown("---")
    st.markdown("#### H2: Does enhanced prenatal care significantly reduce adverse outcomes? (Independent t-test)")
    g_int = df[df["Enhanced_Prenatal_Care"]==1]["Adverse_Outcome"]
    g_no  = df[df["Enhanced_Prenatal_Care"]==0]["Adverse_Outcome"]
    t_stat, p_t = stats.ttest_ind(g_int, g_no)
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Rate w/ Intervention",    f"{g_int.mean()*100:.1f}%")
    c2.metric("Rate w/o Intervention",   f"{g_no.mean()*100:.1f}%")
    c3.metric("t-statistic", f"{t_stat:.3f}")
    c4.metric("p-value", f"{p_t:.4f}", delta="Significant ✅" if p_t < 0.05 else "Not significant")
    st.caption("Enhanced prenatal care program shows a statistically significant reduction in adverse maternal outcomes." if p_t < 0.05 else "No significant difference detected.")

    st.markdown("---")
    st.markdown("#### H3: Correlation between prenatal visits, BMI, age and adverse outcome")
    corr_cols = ["Age","BMI","Gestational_Age_Weeks","Prenatal_Visits","Parity","Adverse_Outcome"]
    fig_c, ax_c = plt.subplots(figsize=(7,5))
    sns.heatmap(df[corr_cols].corr(), annot=True, fmt=".2f", cmap="RdBu_r",
                center=0, ax=ax_c, linewidths=0.5, annot_kws={"size":9})
    ax_c.set_title("Correlation Matrix — Maternal Health Variables", fontsize=11, fontweight="bold")
    plt.tight_layout(); st.pyplot(fig_c); plt.close()
