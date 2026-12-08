#!/usr/bin/env python3
"""
k-anonymity / re-identification-risk experiment on the
"Diabetes 130-US Hospitals for years 1999-2008" dataset (UCI).

Question: if this table were released with only quasi-identifiers an outsider might
know (age band, gender, race, admission type/source, length of stay, main diagnosis,
payer), how many patients are unique or nearly unique - and what does it cost in
data quality to make the table k-anonymous?

Usage:
    python kanon_experiment.py diabetic_data.csv            # k = 5
    python kanon_experiment.py diabetic_data.csv --k 10 --outdir results

Unit of analysis: one row per PATIENT (first encounter of each patient_nbr), so that
repeated visits by the same person are not counted as different people.
"""
import argparse
import os

import numpy as np
import pandas as pd

# ----------------------------------------------------------------------------
# 1. Load and prepare
# ----------------------------------------------------------------------------

NUMERIC_FEATURES = [  # clinical numbers an outsider is assumed NOT to know
    "num_lab_procedures", "num_procedures", "num_medications",
    "number_outpatient", "number_emergency", "number_inpatient", "number_diagnoses",
]


def load_patients(path):
    df = pd.read_csv(path, dtype={"diag_1": str, "payer_code": str})
    n_enc = len(df)
    df = df.sort_values("encounter_id").drop_duplicates("patient_nbr", keep="first")
    df = df.reset_index(drop=True)
    for c in ["race", "gender", "age", "payer_code", "diag_1"]:
        df[c] = df[c].fillna("?").replace("?", "Unknown")
    print(f"Loaded {n_enc} encounters -> {len(df)} patients (first encounter each)")
    return df


# ----------------------------------------------------------------------------
# 2. Raw and generalised versions of each quasi-identifier
# ----------------------------------------------------------------------------

def icd9_chapter(code):
    if code in ("Unknown", "nan"):
        return "Unknown"
    if code[0] in "VE":
        return "External/other (V,E)"
    try:
        x = float(code)
    except ValueError:
        return "Unknown"
    if 250 <= x < 251:
        return "Diabetes (250)"
    bounds = [(140, "Neoplasms"), (240, "Endocrine/other"), (280, "Blood"),
              (290, "Mental"), (320, "Nervous system"), (390, "Sense organs"),
              (460, "Circulatory"), (520, "Respiratory"), (580, "Digestive"),
              (630, "Genitourinary"), (680, "Pregnancy"), (710, "Skin"),
              (740, "Musculoskeletal"), (760, "Congenital"), (780, "Perinatal"),
              (800, "Symptoms"), (1000, "Injury")]
    if x < 140:
        return "Infectious"
    for upper, name in bounds:
        if x < upper:
            return name
    return "Unknown"


AGE_GEN = {"[0-10)": "0-29", "[10-20)": "0-29", "[20-30)": "0-29",
           "[30-40)": "30-59", "[40-50)": "30-59", "[50-60)": "30-59",
           "[60-70)": "60-79", "[70-80)": "60-79",
           "[80-90)": "80+", "[90-100)": "80+"}


def build_frames(df):
    """Return (raw, gen): same column names, original vs generalised values."""
    raw = pd.DataFrame({
        "age": df["age"],
        "gender": df["gender"],
        "race": df["race"],
        "adm_type": df["admission_type_id"].astype(str),
        "adm_source": df["admission_source_id"].astype(str),
        "los": df["time_in_hospital"].astype(str),
        "diag": df["diag_1"].astype(str).str.split(".").str[0],  # 3-digit ICD-9
        "payer": df["payer_code"],
    })
    gen = pd.DataFrame({
        "age": df["age"].map(AGE_GEN).fillna("Unknown"),
        "gender": df["gender"],
        "race": df["race"].where(df["race"].isin(["Caucasian", "AfricanAmerican"]),
                                 "Other/Unknown"),
        "adm_type": df["admission_type_id"].map(
            lambda v: "Emergency/Urgent" if v in (1, 2, 7) else
            ("Elective" if v == 3 else "Other")),
        "adm_source": df["admission_source_id"].map(
            lambda v: "ER" if v == 7 else ("Referral" if v in (1, 2, 3) else "Other")),
        "los": pd.cut(df["time_in_hospital"], [0, 3, 7, 1000],
                      labels=["1-3 days", "4-7 days", "8+ days"]).astype(str),
        "diag": df["diag_1"].map(icd9_chapter),
        "payer": df["payer_code"].map(
            lambda v: "Unknown" if v == "Unknown" else
            ("Medicare" if v == "MC" else
             ("Medicaid" if v == "MD" else
              ("Self-pay" if v == "SP" else "Other insurance")))),
    })
    return raw, gen


# Nested quasi-identifier sets: each adds attributes an outsider might know.
QI_SETS = {
    "Q1 age+gender": ["age", "gender"],
    "Q2 +race": ["age", "gender", "race"],
    "Q3 +admission": ["age", "gender", "race", "adm_type", "adm_source"],
    "Q4 +length of stay": ["age", "gender", "race", "adm_type", "adm_source", "los"],
    "Q5 +main diagnosis": ["age", "gender", "race", "adm_type", "adm_source", "los", "diag"],
    "Q6 +payer": ["age", "gender", "race", "adm_type", "adm_source", "los", "diag", "payer"],
}


# ----------------------------------------------------------------------------
# 3. Risk measures
# ----------------------------------------------------------------------------

def class_sizes(frame, qi):
    return frame.groupby(qi, observed=True)[qi[0]].transform("size")


def risk_stats(frame, qi):
    sizes = class_sizes(frame, qi)
    return {
        "equivalence_classes": int(frame.groupby(qi, observed=True).ngroups),
        "pct_unique (k=1)": round(100 * (sizes == 1).mean(), 2),
        "pct_in_class_k<5": round(100 * (sizes < 5).mean(), 2),
        "min_k": int(sizes.min()),
        # average "prosecutor" risk: chance a record is matched correctly when the
        # attacker knows the target is in the table and knows the QI values = 1/k
        "avg_reid_risk_%": round(100 * (1.0 / sizes).mean(), 2),
    }


def suppress_to_k(frame, qi, k):
    """Remove records in equivalence classes smaller than k. One pass is enough:
    removing small classes does not change the size of classes that stay."""
    keep = class_sizes(frame, qi) >= k
    return keep


# ----------------------------------------------------------------------------
# 4. Utility check: does a readmission model get worse after anonymising?
# ----------------------------------------------------------------------------

def utility_auc(df, frame, qi, mask=None):
    from sklearn.compose import ColumnTransformer
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import cross_val_score
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import OneHotEncoder, StandardScaler

    data = pd.concat([frame[qi].reset_index(drop=True),
                      df[NUMERIC_FEATURES].reset_index(drop=True)], axis=1)
    y = (df["readmitted"] == "<30").astype(int).reset_index(drop=True)
    if mask is not None:
        data, y = data[mask.values], y[mask.values]
    pre = ColumnTransformer([
        ("cat", OneHotEncoder(handle_unknown="ignore", min_frequency=1), qi),
        ("num", StandardScaler(), NUMERIC_FEATURES),
    ])
    model = make_pipeline(pre, LogisticRegression(max_iter=500))
    scores = cross_val_score(model, data, y, cv=3, scoring="roc_auc")
    return round(float(scores.mean()), 4), len(y)


# ----------------------------------------------------------------------------
# 5. Main
# ----------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("csv", help="path to diabetic_data.csv")
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--outdir", default="results")
    ap.add_argument("--no-utility", action="store_true",
                    help="skip the model/AUC comparison (needs scikit-learn)")
    a = ap.parse_args()
    os.makedirs(a.outdir, exist_ok=True)

    df = load_patients(a.csv)
    raw, gen = build_frames(df)
    n = len(df)

    # --- A. re-identification risk before and after generalisation ---------
    rows = []
    for name, qi in QI_SETS.items():
        for label, frame in (("original values", raw), ("generalised", gen)):
            r = risk_stats(frame, qi)
            rows.append({"QI set": name, "version": label, **r})
    risk = pd.DataFrame(rows)
    risk.to_csv(os.path.join(a.outdir, "risk_by_qi_set.csv"), index=False)
    print("\n=== A. Re-identification risk (patient level, N = %d) ===" % n)
    print(risk.to_string(index=False))

    # --- B. generalise + suppress to reach k-anonymity ----------------------
    rows = []
    for name, qi in QI_SETS.items():
        keep = suppress_to_k(gen, qi, a.k)
        kept = gen[keep]
        rows.append({
            "QI set": name,
            f"records suppressed to reach k={a.k} (%)": round(100 * (1 - keep.mean()), 2),
            "min_k after": int(class_sizes(kept, qi).min()) if len(kept) else 0,
            "avg_reid_risk_% after": round(100 * (1.0 / class_sizes(kept, qi)).mean(), 2)
            if len(kept) else np.nan,
        })
    kanon = pd.DataFrame(rows)
    kanon.to_csv(os.path.join(a.outdir, f"k{a.k}_suppression.csv"), index=False)
    print(f"\n=== B. Generalise + suppress to k = {a.k} ===")
    print(kanon.to_string(index=False))

    # --- C. homogeneity (what k-anonymity does NOT protect) -----------------
    rows = []
    positive = (df["readmitted"] == "<30").reset_index(drop=True)
    for name, qi in QI_SETS.items():
        keep = suppress_to_k(gen, qi, a.k)
        kept, pos = gen[keep], positive[keep]
        if len(kept) == 0:
            continue
        tmp = kept[qi].copy()
        tmp["_pos"] = pos.values
        share_pos = tmp.groupby(qi, observed=True)["_pos"].transform("mean")
        rows.append({
            "QI set": name,
            "records in classes where EVERY patient was readmitted <30 d (%)":
                round(100 * (share_pos == 1.0).mean(), 3),
            "records in classes where NO patient was readmitted <30 d (%)":
                round(100 * (share_pos == 0.0).mean(), 2),
        })
    homo = pd.DataFrame(rows)
    homo.to_csv(os.path.join(a.outdir, f"k{a.k}_homogeneity.csv"), index=False)
    print(f"\n=== C. Homogeneity inside k={a.k} classes (attribute disclosure) ===")
    print(homo.to_string(index=False))

    # --- D. utility: readmission model AUC, original vs anonymised ----------
    if not a.no_utility:
        try:
            rows = []
            for name in ("Q3 +admission", "Q5 +main diagnosis", "Q6 +payer"):
                qi = QI_SETS[name]
                auc_raw, n_raw = utility_auc(df, raw, qi)
                keep = suppress_to_k(gen, qi, a.k)
                auc_gen, n_gen = utility_auc(df, gen, qi, mask=keep)
                rows.append({"QI set": name, "AUC original": auc_raw, "n original": n_raw,
                             f"AUC generalised+k={a.k}": auc_gen, "n kept": n_gen})
            util = pd.DataFrame(rows)
            util.to_csv(os.path.join(a.outdir, f"k{a.k}_utility_auc.csv"), index=False)
            print("\n=== D. Utility: 3-fold CV AUC for 'readmitted within 30 days' ===")
            print(util.to_string(index=False))
        except ImportError:
            print("\n(D skipped: install scikit-learn to run the utility check)")

    # --- chart --------------------------------------------------------------
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        piv = risk.pivot(index="QI set", columns="version", values="pct_unique (k=1)")
        piv = piv.loc[list(QI_SETS)]
        ax = piv.plot(kind="bar", figsize=(8, 4.5), rot=25)
        ax.set_ylabel("patients unique on the quasi-identifiers (%)")
        ax.set_title("Share of unique patients as more attributes are known")
        plt.tight_layout()
        plt.savefig(os.path.join(a.outdir, "unique_share_by_qi_set.png"), dpi=150)
        print(f"\nSaved chart and CSV files in '{a.outdir}/'")
    except ImportError:
        print(f"\nSaved CSV files in '{a.outdir}/' (install matplotlib for the chart)")


if __name__ == "__main__":
    main()
