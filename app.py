"""CreditIQ: interactive Streamlit dashboard.
Run:  streamlit run app.py   (keep credit_risk_dataset.csv in the same folder)
Rebuilds the notebook's cleaning, 60/20/20 split (seed 42) and models at startup."""
from pathlib import Path
import numpy as np, pandas as pd, altair as alt, streamlit as st
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, brier_score_loss, f1_score, precision_score,
                             recall_score, roc_auc_score, roc_curve)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

st.set_page_config(page_title="CreditIQ", page_icon="📊", layout="wide")
TEAL, RUST, GRAY = "#176D77", "#B8503C", "#75849A"
import inspect
WIDE = {"width": "stretch"} if "width" in inspect.signature(st.altair_chart).parameters else {"use_container_width": True}
SEED = 42
TARGET, GRADE, RATE = "loan_status", "loan_grade", "loan_int_rate"
AMOUNT, AGE, INCOME, EMP = "loan_amnt", "person_age", "person_income", "person_emp_length"
HOME, PURPOSE, PRIOR, HIST, BURDEN = ("person_home_ownership", "loan_intent",
                                      "cb_person_default_on_file", "cb_person_cred_hist_length", "loan_percent_income")
BASE = [AGE, INCOME, HOME, EMP, PURPOSE, AMOUNT, BURDEN, PRIOR, HIST]
CATEGORICAL = {HOME, PURPOSE, PRIOR, GRADE}
ENG = ["loan_income_exact", "credit_history_age_share"]
GRADES = list("ABCDEFG")
CSV = Path(__file__).with_name("credit_risk_dataset.csv")

def add_features(f):
    return f.assign(loan_income_exact=f[AMOUNT] / f[INCOME].where(f[INCOME] > 0),
                    credit_history_age_share=f[HIST] / (f[AGE] - 18).clip(lower=1))

def pipe(cols, est):
    num = [c for c in cols if c not in CATEGORICAL]; cat = [c for c in cols if c in CATEGORICAL]
    t = []
    if num: t.append(("num", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), num))
    if cat: t.append(("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False, drop="first"), cat))
    return make_pipeline(ColumnTransformer(t), est)

SPECS = {
    "A": (BASE, lambda: LogisticRegression(max_iter=1500)),
    "B": (BASE + [GRADE], lambda: LogisticRegression(max_iter=1500)),
    "C": ([GRADE], lambda: LogisticRegression(max_iter=1500)),
    "D": (BASE + ENG, lambda: GradientBoostingClassifier(n_estimators=140, learning_rate=.06, max_depth=3, min_samples_leaf=25, random_state=SEED)),
    "D + grade": (BASE + ENG + [GRADE], lambda: GradientBoostingClassifier(n_estimators=140, learning_rate=.06, max_depth=3, min_samples_leaf=25, random_state=SEED)),
    "Decision tree": (BASE + ENG, lambda: DecisionTreeClassifier(max_depth=4, min_samples_leaf=80, random_state=SEED)),
    "Random forest": (BASE + ENG, lambda: RandomForestClassifier(n_estimators=150, max_depth=12, min_samples_leaf=20, n_jobs=1, random_state=SEED)),
    "Dummy": (BASE, lambda: DummyClassifier(strategy="prior")),
}

@st.cache_resource(show_spinner="Training the CreditIQ models (about a minute, first run only)...")
def build():
    raw = pd.read_csv(CSV)
    loans = raw.drop_duplicates().copy()
    loans = loans.loc[loans[AGE].between(18, 100)].copy()
    bad = loans[EMP].gt(loans[AGE] - 14) | loans[EMP].lt(0)
    loans.loc[bad, EMP] = np.nan
    loans = add_features(loans)
    tv, test = train_test_split(loans, test_size=.20, stratify=loans[TARGET], random_state=SEED)
    train, val = train_test_split(tv, test_size=.25, stratify=tv[TARGET], random_state=SEED)
    models, pds, thr = {}, {}, {}
    for n, (cols, mk) in SPECS.items():
        m = pipe(cols, mk()).fit(train[cols], train[TARGET]); models[n] = m
        thr[n] = float(np.quantile(m.predict_proba(val[cols])[:, 1], .70))
        pds[n] = m.predict_proba(test[cols])[:, 1]
    return loans, test.reset_index(drop=True), models, pds, thr

loans, test, models, pds, thr = build()
y = test[TARGET].to_numpy()

def metrics_row(n):
    p = pds[n]; f = p >= thr[n]
    return {"Model": n, "ROC-AUC": roc_auc_score(y, p), "Avg precision": average_precision_score(y, p),
            "Brier": brier_score_loss(y, p), "Precision": precision_score(y, f, zero_division=0),
            "Recall": recall_score(y, f, zero_division=0), "F1": f1_score(y, f, zero_division=0)}

st.sidebar.title("CreditIQ")
st.sidebar.caption("Does lender grade improve loan default prediction?")
page = st.sidebar.radio("View", ["Overview", "Models", "Borrower scorer", "Portfolio stress", "Limits & next steps"])
st.sidebar.caption(f"Holdout: {len(test):,} loans, {int(y.sum()):,} defaults")

def bar(df, x, yc, fmt=".1%", color=TEAL, h=300, sort=None, colcol=None):
    base = alt.Chart(df).encode(x=alt.X(x, sort=sort, title=None, axis=alt.Axis(labelAngle=0)),
                                y=alt.Y(yc, title=None, axis=alt.Axis(format=fmt if "%" in fmt else "~s")))
    c = base.mark_bar(color=color) if colcol is None else base.mark_bar().encode(color=alt.Color(colcol, scale=None, legend=None))
    t = base.mark_text(dy=-8).encode(text=alt.Text(yc, format=fmt))
    return (c + t).properties(height=h)

if page == "Overview":
    st.header("Grade adds real ranking power")
    st.write("Adding the lender's A–G grade lifts logistic ROC-AUC from 0.800 to 0.866. Boosting with grade reaches 0.918. "
             "The lift shrinks to +0.014 once the quoted rate is in the model, so grade and pricing overlap.")
    m = {n: roc_auc_score(y, pds[n]) for n in ["A", "B", "D + grade"]}
    c = st.columns(5)
    c[0].metric("Logistic AUC, no grade", f"{m['A']:.3f}"); c[1].metric("With grade", f"{m['B']:.3f}", f"{m['B']-m['A']:+.3f}")
    c[2].metric("Boosting + grade", f"{m['D + grade']:.3f}"); c[3].metric("Cleaned loans", f"{len(loans):,}")
    c[4].metric("Default rate", f"{loans[TARGET].mean():.2%}")
    g = loans.groupby(GRADE).agg(Loans=(TARGET, "size"), Defaults=(TARGET, "sum"), Quote=(RATE, "mean")).reset_index()
    g["Default rate"] = g["Defaults"] / g["Loans"]; g["col"] = np.where(g["Default rate"] > .5, RUST, TEAL)
    a, b = st.columns(2)
    with a:
        st.subheader("Default rate by grade"); st.caption("Grade G has only 64 loans.")
        st.altair_chart(bar(g, f"{GRADE}:N", "Default rate:Q", colcol="col"), **WIDE)
    with b:
        st.subheader("Grade profile")
        st.dataframe(g.drop(columns="col").style.format({"Loans": "{:,}", "Defaults": "{:,}", "Quote": "{:.2f}%", "Default rate": "{:.2%}"}), hide_index=True, **WIDE)
    a, b = st.columns(2)
    l2 = loans.assign(Burden=pd.cut(loans[BURDEN], [0, .1, .2, .3, .4, 1], labels=["<10%", "10-20%", "20-30%", "30-40%", ">40%"]))
    with a:
        st.subheader("Default rate by loan-to-income burden")
        d = l2.groupby("Burden", observed=True)[TARGET].mean().reset_index(name="Default rate")
        st.altair_chart(bar(d, "Burden:N", "Default rate:Q", sort=None), **WIDE)
    with b:
        st.subheader("Default rate by purpose")
        d = loans.groupby(PURPOSE)[TARGET].mean().reset_index(name="Default rate")
        st.altair_chart(bar(d, f"{PURPOSE}:N", "Default rate:Q", color=GRAY), **WIDE)

elif page == "Models":
    st.header("Model comparison")
    st.caption("All metrics use the same held-out test loans, at validation-selected cutoffs.")
    mt = pd.DataFrame([metrics_row(n) for n in SPECS]).sort_values("ROC-AUC", ascending=False)
    st.dataframe(mt.style.format({k: "{:.3f}" for k in mt.columns[1:]}).highlight_max(subset=["ROC-AUC"], color="#e6f0ef"), hide_index=True, **WIDE)
    a, b = st.columns(2)
    with a:
        st.subheader("ROC curves")
        rows = []
        for n in ["A", "B", "D", "D + grade"]:
            f, t, _ = roc_curve(y, pds[n]); rows += [{"FPR": i, "TPR": j, "Model": n} for i, j in zip(f[::8], t[::8])]
        ch = alt.Chart(pd.DataFrame(rows)).mark_line().encode(x="FPR:Q", y="TPR:Q", color=alt.Color("Model:N", scale=alt.Scale(domain=["A", "B", "D", "D + grade"], range=[GRAY, TEAL, "#9bb0b3", RUST])))
        diag = alt.Chart(pd.DataFrame({"x": [0, 1], "y": [0, 1]})).mark_line(strokeDash=[4, 4], color="gray").encode(x="x", y="y")
        st.altair_chart((ch + diag).properties(height=340), **WIDE)
    with b:
        st.subheader("Cutoff explorer")
        mdl = st.radio("Model", ["A", "B", "D", "D + grade"], index=3, horizontal=True)
        cut = st.slider("Flag loans with PD at or above", 0.02, 0.90, round(thr[mdl], 2), 0.01)
        f = pds[mdl] >= cut
        tn, fp, fn, tp = ((~f) & (y == 0)).sum(), (f & (y == 0)).sum(), ((~f) & (y == 1)).sum(), (f & (y == 1)).sum()
        cm = pd.DataFrame([[tn, fp], [fn, tp]], index=["Actual repay", "Actual default"], columns=["Predicted repay", "Predicted default"])
        st.dataframe(cm.style.format("{:,}"), **WIDE)
        st.write(f"**Recall {tp/(tp+fn):.1%}** · precision {tp/max(tp+fp,1):.1%} · flags {f.mean():.1%} of loans · {fp:,} false alarms · {fn:,} missed defaults")
    st.subheader("Calibration by decile")
    rows = []
    for n in ["A", "B", "D + grade"]:
        q = pd.qcut(pds[n], 10, labels=False, duplicates="drop")
        d = pd.DataFrame({"p": pds[n], "y": y, "q": q}).groupby("q").mean()
        rows += [{"Predicted": a_, "Observed": b_, "Model": n} for a_, b_ in zip(d.p, d.y)]
    ch = alt.Chart(pd.DataFrame(rows)).mark_line(point=True).encode(x="Predicted:Q", y="Observed:Q", color="Model:N")
    diag = alt.Chart(pd.DataFrame({"x": [0, 1], "y": [0, 1]})).mark_line(strokeDash=[4, 4], color="gray").encode(x="x", y="y")
    st.altair_chart((ch + diag).properties(height=320), **WIDE)

elif page == "Borrower scorer":
    st.header("Score a single borrower")
    st.write("Change the borrower, then change only the assigned grade. Model A never sees grade, so it stays flat.")
    a, b = st.columns([1, 1.2])
    with a:
        age = st.number_input("Age", 18, 100, 29); inc = st.number_input("Annual income", 1000, 5_000_000, 63533, 500)
        emp = st.number_input("Employment (years)", 0, 41, 0); amt = st.number_input("Loan amount", 500, 35000, 5400, 100)
        hist = st.number_input("Credit history (years)", 0, 40, 7)
        home = st.selectbox("Home ownership", sorted(loans[HOME].unique()), index=3)
        purpose = st.selectbox("Purpose", sorted(loans[PURPOSE].unique()), index=4)
        prior = st.selectbox("Prior default on file", ["N", "Y"]); grade = st.selectbox("Assigned lender grade", GRADES)
    def row(g):
        return add_features(pd.DataFrame([{AGE: age, INCOME: inc, HOME: home, EMP: emp, PURPOSE: purpose, AMOUNT: amt,
                                           BURDEN: round(amt / inc, 2), PRIOR: prior, HIST: hist, GRADE: g}]))
    def pd_of(n, g): return float(models[n].predict_proba(row(g)[SPECS[n][0]])[0, 1])
    with b:
        p = {n: pd_of(n, grade) for n in ["A", "B", "D + grade"]}
        c = st.columns(4)
        c[0].metric("Model A (no grade)", f"{p['A']:.1%}"); c[1].metric("Model B (+ grade)", f"{p['B']:.1%}")
        c[2].metric("D + grade", f"{p['D + grade']:.1%}"); c[3].metric("Model B expected loss (60% LGD)", f"{p['B']*.6*amt:,.0f}")
        sw = pd.DataFrame([{"Grade": g, "Model": n, "PD": pd_of(n, g)} for g in GRADES for n in ["A", "B", "D + grade"]])
        ch = alt.Chart(sw).mark_line(point=True).encode(x=alt.X("Grade:N", axis=alt.Axis(labelAngle=0)), y=alt.Y("PD:Q", axis=alt.Axis(format="%")),
                                                        color=alt.Color("Model:N", scale=alt.Scale(domain=["A", "B", "D + grade"], range=[GRAY, TEAL, RUST])))
        st.altair_chart(ch.properties(height=320), **WIDE)
        st.caption("Feature-sensitivity demo, not the effect of changing a real borrower's grade.")

elif page == "Portfolio stress":
    st.header("Portfolio stress and approval policy")
    preset = st.radio("Scenario", ["Base", "Moderate", "Severe", "Custom"], horizontal=True)
    pm0, lg0 = {"Base": (1.0, .60), "Moderate": (1.25, .65), "Severe": (1.5, .75)}.get(preset, (1.0, .60))
    c = st.columns(3)
    pm = c[0].slider("PD multiplier", .8, 2.0, pm0, .05); lg = c[1].slider("Loss given default", .3, .9, lg0, .01)
    ap = c[2].slider("Approval share", .3, .95, .70, .01)
    ead = test[AMOUNT].to_numpy(); rate = test[RATE].to_numpy() / 100
    elig = np.flatnonzero(np.isfinite(rate)); n_app = int(np.floor(ap * len(elig)))
    rows = []
    for n in ["A", "B", "C", "D", "D + grade"]:
        ecl = (np.minimum(pds[n] * pm, 1) * lg * ead).sum() / 1e6
        acc = elig[np.argsort(pds[n][elig], kind="stable")[:n_app]]
        ex = ead[acc].sum(); ret = ((rate[acc] - .05) * ead[acc] - y[acc] * lg * ead[acc]).sum() / ex
        rows.append({"Model": n, "ECL (millions)": ecl, "Approved": n_app, "Defaults approved": int(y[acc].sum()),
                     "Default rate": y[acc].mean(), "Outcome return proxy": ret})
    df = pd.DataFrame(rows)
    a, b = st.columns(2)
    with a: st.subheader("Expected credit loss (millions)"); st.altair_chart(bar(df, "Model:N", "ECL (millions):Q", fmt=".2f", sort=None), **WIDE)
    with b: st.subheader("Defaults among approved loans"); st.altair_chart(bar(df, "Model:N", "Defaults approved:Q", fmt=",d", color=RUST, sort=None), **WIDE)
    st.dataframe(df.style.format({"ECL (millions)": "{:.3f}", "Approved": "{:,}", "Defaults approved": "{:,}", "Default rate": "{:.2%}", "Outcome return proxy": "{:.2%}"}), hide_index=True, **WIDE)
    st.caption(f"Each model approves its {n_app:,} lowest-PD loans among {len(elig):,} with a quoted rate. Return proxy = (quote − 4% funding − 1% servicing) × amount less outcome loss, over approved exposure. A proxy, not realised cash flow.")

else:
    st.header("What the evidence supports, and what it does not")
    a, b, c = st.columns(3)
    a.subheader("Supported"); a.markdown("- Paired AUC gain +0.066 (95% CI +0.056 to +0.075) for logistic regression\n- Gain holds for boosting (+0.049) and after removing redundant ratios and age\n- At equal volume, Model B approves 141 fewer eventual defaults than Model A")
    b.subheader("Not established"); b.markdown("- Aggregate loss-estimate improvement is inconclusive\n- No dates, rejected applicants, recoveries or cash flows\n- Grade timing is unverified\n- Grade G has only 64 loans")
    c.subheader("Next step"); c.markdown("- Shadow pilot: run A, B and D + grade side by side\n- Validate on a later cohort and review subgroup outcomes\n- Set the cutoff against review capacity and error costs")
