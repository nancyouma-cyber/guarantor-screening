import streamlit as st
import joblib
import pandas as pd
import os

st.set_page_config(page_title="Loan guarantor screening", layout="centered")

@st.cache_resource
def load(name):
    return joblib.load(f"deploy/{name}.joblib")

def build_row(b, cats, nums, flags=None):
    row = pd.DataFrame(0.0, index=[0], columns=b["columns"])
    for var, val in cats.items():
        col = f"{var}_{val}"
        if col in row.columns:          # reference category has no column (all zeros)
            row.loc[0, col] = 1.0
    for c, v in nums.items():
        row.loc[0, c] = v
    if flags:
        for c, v in flags.items():
            row.loc[0, c] = float(v)
    scaled = row.copy()
    scaled[b["numeric_cols"]] = b["scaler"].transform(row[b["numeric_cols"]])
    return scaled

def show(label, prob, pred):
    st.subheader(label)
    st.metric("Screening score", f"{prob:.2f}")
    if pred == 1:
        st.warning("Flagged: higher likelihood than typical.")
    else:
        st.success("Not flagged.")

st.title("Loan guarantor screening")
st.caption("Research prototype based on the 2024 FinAccess survey. It is a screening "
           "aid for awareness and education, not a basis for individual decisions.")

stage = st.radio("Choose the question",
                 ["Stage 1: Is this person likely to become a guarantor?",
                  "Stage 2: Is a guarantor likely to lose money?"])

if stage.startswith("Stage 1"):
    b = load("stage1")
    st.header("Respondent profile")
    cats = {v: st.selectbox(v, b["choices"][v],
                            index=b["choices"][v].index(b["defaults"][v]))
            for v in b["choices"]}
    nums = {
        "Age": st.number_input("Age", 18, 100, int(b["num_defaults"]["Age"])),
        "Num Children": st.number_input("Number of children", 0, 20, 2),
        "Monthly Income": st.number_input("Monthly income (KES)", 0, 500000, int(b["num_defaults"]["Monthly Income"])),
        "Best Month Income": st.number_input("Best month income (KES)", 0, 500000, int(b["num_defaults"]["Best Month Income"])),
        "Worst Month Income": st.number_input("Worst month income (KES)", 0, 500000, int(b["num_defaults"]["Worst Month Income"])),
    }
    if st.button("Screen"):
        X = build_row(b, cats, nums)
        prob = b["model"].predict_proba(X)[0, 1]
        show("Result: guarantor status", prob, int(b["model"].predict(X)[0]))
else:
    b = load("stage2")
    st.header("Guarantor profile")
    cats = {v: st.selectbox(v, b["choices"][v],
                            index=b["choices"][v].index(b["defaults"].get(v, b["choices"][v][0])))
            for v in b["choices"]}
    st.markdown("**Institutions guaranteed for**")
    flags = {c: st.checkbox(c.replace("Guaranteed: ", "")) for c in b["institution_cols"]}
    nums = {
        "Age": st.number_input("Age", 18, 100, int(b["num_defaults"]["Age"])),
        "Num Children": st.number_input("Number of children", 0, 20, 3),
        "Monthly Income": st.number_input("Monthly income (KES)", 0, 500000, int(b["num_defaults"]["Monthly Income"])),
        "Best Month Income": st.number_input("Best month income (KES)", 0, 500000, int(b["num_defaults"]["Best Month Income"])),
        "Worst Month Income": st.number_input("Worst month income (KES)", 0, 500000, int(b["num_defaults"]["Worst Month Income"])),
        "num_institutions_guaranteed": float(sum(flags.values())),
    }
    if st.button("Screen"):
        X = build_row(b, cats, nums, flags)
        prob = b["model"].predict_proba(X)[0, 1]
        show("Result: loss as a guarantor", prob, int(b["model"].predict(X)[0]))

st.divider()
st.caption("Class-weighted logistic regression. Test-set recall 0.78 (Stage 1) and 0.62 (Stage 2); "
           "F1 about 0.42 and 0.41. The score is not a calibrated probability.")