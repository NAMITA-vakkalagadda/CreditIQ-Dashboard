import os
import joblib
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title="CreditIQ | Credit Risk Analytics", page_icon="📊", layout="wide")

@st.cache_resource
def load_artifacts():
    m1 = joblib.load("m1_borrower_only.pkl")
    m2 = joblib.load("m2_borrower_plus_grade.pkl")
    m3 = joblib.load("m3_grade_only.pkl")
    m4 = joblib.load("m4_gradient_boosting.pkl")
    ai_indep = joblib.load("ai_independent_scorer.pkl")
    fin_params = joblib.load("financial_params.pkl")
    grade_df = pd.read_csv("grade_analysis.csv")
    model_df = pd.read_csv("model_comparison.csv")
    ecl_df = pd.read_csv("ecl_analysis.csv")
    ai_df = pd.read_csv("ai_grade_analysis.csv")
    return m1, m2, m3, m4, ai_indep, fin_params, grade_df, model_df, ecl_df, ai_df

if not os.path.exists("m2_borrower_plus_grade.pkl"):
    st.error("Model files not found. Run `python run_all.py` first!")
    st.stop()

m1, m2, m3, m4, ai_indep, fin_params, grade_df, model_df, ecl_df, ai_df = load_artifacts()

st.title("📊 CreditIQ: Intelligent Credit Risk & Lender Grade Analytics")
st.caption("MBA Finance Capstone | Empirical Evaluation of LendingClub Loan Grades (n = 104,496 Matured Loans)")

tab1, tab2, tab3 = st.tabs(["1. Research Findings (H1–H4)", "2. Live Loan Simulator", "3. ECL & Stress Testing"])

with tab1:
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Out-of-Time Test EAD", "$280.9M", "19,501 Loans (Dec 2015)")
    c2.metric("Incremental AUC Lift (H2)", "+0.0091", "M2 (0.7389) vs M1 (0.7298)")
    c3.metric("Calibration Improvement (H3)", "-0.0013 Brier", "0.1453 -> 0.1439 (Better)")
    c4.metric("ECL Error Reduction (H4)", "-4.01% vs -5.19%", "Closer to $39.9M Realized")
    st.divider()
    st.subheader("Formal Hypothesis Testing Summary (H1–H4)")
    hyp_table = pd.DataFrame({
        "Hypothesis": ["H1: Grade-Default Association", "H2: Incremental Discrimination", "H3: Probability Calibration", "H4: Expected Loss (ECL) Accuracy"],
        "Statistical / Financial Test": ["Chi-Square Test of Independence", "Out-of-Time ROC-AUC (M2 vs. M1)", "Out-of-Time Brier Score (M2 vs. M1)", "Portfolio ECL vs. Realized Net Loss"],
        "Empirical Result": ["chi2 = 9,395.54 (p < 0.0001)", "0.7298 -> 0.7389 (+0.0091 lift)", "0.1453 -> 0.1439 (-0.0013 error)", "Underestimation drops from -5.19% to -4.01%"],
        "Verdict": ["Reject H0 (Significant)", "Reject H0 (Significant)", "Reject H0 (Significant)", "Reject H0 (Economically Valuable)"]
    })
    st.dataframe(hyp_table, use_container_width=True, hide_index=True)

    col_a, col_b = st.columns(2)
    with col_a:
        st.subheader("ML Model Benchmark (Out-of-Time Test)")
        st.dataframe(model_df[["Model", "ROC_AUC", "PR_AUC", "Brier_Score", "F1_Score"]], use_container_width=True, hide_index=True)
    with col_b:
        st.subheader("Observed Default Rate: Lender vs. AI Grade")
        comp_chart = pd.DataFrame({
            "Grade": grade_df["grade"],
            "Lender Grade Default Rate (%)": (grade_df["default_rate"] * 100).round(2),
            "AI Independent Grade Default Rate (%)": (ai_df["observed_default_rate"] * 100).round(2)
        }).set_index("Grade")
        st.bar_chart(comp_chart)

with tab2:
    st.subheader("Interactive Borrower Risk & Lender Grade Experiment")
    st.write("Adjust borrower financials below, then **toggle the Lender Grade (A–G)** to see how much the lender's grade shifts predicted default risk and Expected Credit Loss.")
    left, right = st.columns([1.1, 1.3])
    with left:
        st.markdown("**1. Borrower & Loan Inputs**")
        loan_amnt = st.slider("Loan Amount ($)", 1000, 35000, 15000, step=500)
        annual_inc = st.number_input("Annual Income ($)", min_value=15000, max_value=500000, value=65000, step=2500)
        fico_avg = st.slider("FICO Credit Score", 660, 845, 695, step=5)
        dti = st.slider("Debt-to-Income Ratio (DTI %)", 0.0, 45.0, 18.5, step=0.5)
        revol_util = st.slider("Revolving Credit Utilization (%)", 0.0, 100.0, 50.0, step=1.0)
        c_in1, c_in2 = st.columns(2)
        term = c_in1.selectbox("Loan Term", ["36 months", "60 months"])
        purpose = c_in2.selectbox("Purpose", ["debt_consolidation", "credit_card", "home_improvement", "small_business", "major_purchase", "car", "medical", "other"])
        c_in3, c_in4 = st.columns(2)
        home_ownership = c_in3.selectbox("Home Ownership", ["MORTGAGE", "RENT", "OWN"])
        emp_length = c_in4.selectbox("Employment Length", ["10+ years", "5 years", "3 years", "1 year", "< 1 year"])
        st.markdown("**2. Research Toggle: Assigned Lender Grade**")
        lender_grade = st.select_slider("Select Lender Grade (Hold Borrower Fixed)", options=["A", "B", "C", "D", "E", "F", "G"], value="C")

    months = 36 if term == "36 months" else 60
    est_rate = {"A": 0.068, "B": 0.100, "C": 0.132, "D": 0.167, "E": 0.191, "F": 0.234, "G": 0.275}[lender_grade]
    r_m = est_rate / 12.0
    installment = loan_amnt * (r_m * (1 + r_m)**months) / ((1 + r_m)**months - 1)

    input_df = pd.DataFrame([{
        "annual_inc": float(annual_inc), "dti": float(dti), "loan_amnt": float(loan_amnt), "installment": float(installment),
        "fico_avg": float(fico_avg), "delinq_2yrs": 0.0, "inq_last_6mths": 1.0, "revol_util": float(revol_util),
        "revol_bal": 12000.0, "loan_to_income": loan_amnt / max(annual_inc, 1),
        "installment_income_ratio": installment / max(annual_inc / 12.0, 1), "credit_history_years": 15.0,
        "term": term, "purpose": purpose, "home_ownership": home_ownership, "emp_length": emp_length, "grade": lender_grade
    }])

    base_cols = ['annual_inc', 'dti', 'loan_amnt', 'installment', 'fico_avg', 'delinq_2yrs', 'inq_last_6mths', 'revol_util', 'revol_bal', 'loan_to_income', 'installment_income_ratio', 'credit_history_years', 'term', 'purpose', 'home_ownership', 'emp_length']
    grade_cols = base_cols + ['grade']

    pd_m1 = float(m1.predict_proba(input_df[base_cols])[0, 1])
    pd_m2 = float(m2.predict_proba(input_df[grade_cols])[0, 1])
    pd_m3 = float(m3.predict_proba(input_df[['grade']])[0, 1])
    pd_m4 = float(m4.predict_proba(input_df[grade_cols])[0, 1])
    pd_ai = float(ai_indep.predict_proba(input_df[base_cols])[0, 1])

    labels = ["A", "B", "C", "D", "E", "F", "G"]
    ai_grade = labels[int(np.digitize(pd_ai, fin_params["ai_cutoffs"]))]
    lgd = fin_params["lgd_map"].get(lender_grade, fin_params["overall_lgd"])
    ecl_m2 = pd_m2 * lgd * loan_amnt
    ecl_m1 = pd_m1 * lgd * loan_amnt

    with right:
        st.markdown("**3. Real-Time Risk & Financial Valuation**")
        k1, k2, k3 = st.columns(3)
        k1.metric("M2 Default Prob (PD)", f"{pd_m2:.1%}", f"{(pd_m2 - pd_m1)*100:+.1f} pp vs Borrower-Only")
        k2.metric("Expected Credit Loss", f"${ecl_m2:,.0f}", f"${ecl_m2 - ecl_m1:+,.0f} Grade Impact")
        k3.metric("AI Independent Grade", f"Grade {ai_grade}", f"Lender Assigned: {lender_grade}")
        st.write("")
        sim_chart = pd.DataFrame({
            "Model": ["M1: Borrower Only", "M2: Borrower + Grade", "M3: Grade Only", "M4: Gradient Boosting", "AI Independent (No Grade)"],
            "Predicted Default Probability (%)": [pd_m1*100, pd_m2*100, pd_m3*100, pd_m4*100, pd_ai*100]
        }).set_index("Model")
        st.bar_chart(sim_chart)
        if pd_m2 < 0.15:
            st.success(f"**Underwriting Recommendation: APPROVE** — Low risk profile (PD {pd_m2:.1%}, Empirical LGD {lgd:.1%}).")
        elif pd_m2 < 0.30:
            st.warning(f"**Underwriting Recommendation: APPROVE WITH RISK PRICING** — Moderate risk profile (PD {pd_m2:.1%}, Empirical LGD {lgd:.1%}).")
        else:
            st.error(f"**Underwriting Recommendation: DECLINE / MANUAL REVIEW** — High default risk (PD {pd_m2:.1%}, Expected Loss ${ecl_m2:,.0f}).")

with tab3:
    st.subheader("Portfolio Expected Credit Loss (ECL) & Macro Stress Simulator")
    stress_mult = st.slider("Macroeconomic PD Stress Multiplier (1.0x = Baseline, 1.5x = Severe Recession)", 1.0, 2.0, 1.25, step=0.05)
    stressed_ecl = (ecl_df["ecl_m4_gb"] * stress_mult).sum()
    realized_total = ecl_df["realized_loss"].sum()
    net_profit_total = ecl_df["net_cash_profit_proxy"].sum()

    s1, s2, s3 = st.columns(3)
    s1.metric("Realized Net Principal Loss", f"${realized_total/1e6:.2f}M")
    s2.metric(f"Stressed Portfolio ECL ({stress_mult:.2f}x)", f"${stressed_ecl/1e6:.2f}M", f"+${(stressed_ecl - ecl_df['ecl_m4_gb'].sum())/1e6:.2f}M vs Base")
    s3.metric("Realized Net Cash Profit Proxy", f"${net_profit_total/1e6:.2f}M", "Grades A-C: +$9.24M | D-G: -$5.51M")
    st.divider()
    c_left, c_right = st.columns(2)
    with c_left:
        st.markdown("**Realized Loss vs. Stressed ECL by Grade ($ Millions)**")
        loss_chart = pd.DataFrame({
            "Grade": ecl_df["grade"],
            "Realized Loss ($M)": (ecl_df["realized_loss"] / 1e6).round(2),
            "Base M4 ECL ($M)": (ecl_df["ecl_m4_gb"] / 1e6).round(2),
            f"Stressed ECL {stress_mult:.2f}x ($M)": (ecl_df["ecl_m4_gb"] * stress_mult / 1e6).round(2)
        }).set_index("Grade")
        st.bar_chart(loss_chart)
    with c_right:
        st.markdown("**Net Cash Profit Proxy by Grade ($ Millions)**")
        profit_chart = pd.DataFrame({
            "Grade": ecl_df["grade"],
            "Net Cash Profit ($M)": (ecl_df["net_cash_profit_proxy"] / 1e6).round(2)
        }).set_index("Grade")
        st.bar_chart(profit_chart)
