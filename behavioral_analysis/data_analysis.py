import pandas as pd
import numpy as np
from pathlib import Path

import matplotlib.pyplot as plt
import seaborn as sns

from scipy.stats import ttest_rel, pearsonr
import statsmodels.formula.api as smf
import statsmodels.api as sm
from statsmodels.formula.api import ols

import pingouin as pg


# ===============================
# 1. LOAD DATA
# ===============================

def load_behavioral_data(base_path: str) -> pd.DataFrame:
    """Recursively load all results.csv files under subject_*/run_* directories."""
    base_path = Path(base_path)
    all_data = []

    for subject_dir in sorted(base_path.glob("subject_*")):
        for run_dir in sorted(subject_dir.glob("run_*")):
            file = run_dir / "results.csv"
            if not file.exists():
                print(f"  WARNING: missing {file}, skipping.")
                continue

            df = pd.read_csv(file)
            df["subject"] = subject_dir.name
            df["run"] = run_dir.name
            all_data.append(df)

    if not all_data:
        raise FileNotFoundError(f"No results.csv files found under {base_path}")

    data = pd.concat(all_data, ignore_index=True)
    print(f"Loaded {len(data)} rows from {len(all_data)} files.")
    return data


# ===============================
# 2. PARSE STIMULUS STRUCTURE
# ===============================

def parse_stimuli(data: pd.DataFrame) -> pd.DataFrame:
    """
    Extract root and progression number from stimulus filenames.
    E.g. 'D_2.wav' → root='D', progression='2'
         'Ab_1.wav' → root='Ab', progression='1'
    """
    data = data.copy()
    data["chord progression name"] = data["chord progression name"].str.strip()

    # Split on the LAST underscore to safely handle roots like 'Ab', 'Eb', 'F#'
    # 'Ab_1.wav' → ['Ab', '1.wav']
    split = data["chord progression name"].str.rsplit("_", n=1)
    data["root"]        = split.str[0]
    data["progression"] = split.str[1].str.replace(".wav", "", regex=False)

    return data


# ===============================
# 3. LOAD GOLD-MSI
# ===============================

def load_gold_msi(data: pd.DataFrame, questionnaire_path: str) -> pd.DataFrame:
    """Merge Gold-MSI general sophistication score onto the main dataframe."""
    gms = pd.read_excel(questionnaire_path)
    gms = gms[["Participant No", "FG (General Sophistication)"]].dropna(subset=["Participant No"])

    def format_subject(x):
        x = str(x).strip()
        if x.startswith("subject_"):
            return x
        return f"subject_{int(float(x)):02d}"

    gms["subject"]  = gms["Participant No"].apply(format_subject)
    gms = gms[["subject", "FG (General Sophistication)"]].rename(
        columns={"FG (General Sophistication)": "gold_msi"}
    )

    data["subject"] = data["subject"].astype(str)
    gms["subject"]  = gms["subject"].astype(str)

    n_before = data["subject"].nunique()
    data = data.merge(gms, on="subject", how="left")
    missing = data[data["gold_msi"].isna()]["subject"].unique()
    if len(missing):
        print(f"  WARNING: Gold-MSI missing for {len(missing)} subject(s): {missing}")
    print(f"  Gold-MSI merged for {n_before} subjects.")
    return data


# ===============================
# 4. CONTEXT T-TEST  (BUG FIX)
# ===============================

def context_ttest(data: pd.DataFrame):
    """
    Paired t-test comparing mean grade in context_1 vs context_2.

    BUG FIX: pivot before extracting the two arrays so that rows are
    aligned by subject. The original code used positional indexing on
    two independently-filtered Series, which could be misaligned and
    cause t = inf / p = 0.
    """
    subject_context = (
        data.groupby(["subject", "context"])["grade"]
        .mean()
        .reset_index()
    )

    # Pivot → one row per subject, one column per context
    pivot = subject_context.pivot(index="subject", columns="context", values="grade")

    # Drop subjects that don't have BOTH contexts (can't be paired)
    n_before = len(pivot)
    pivot = pivot.dropna(subset=["context_1", "context_2"])
    if len(pivot) < n_before:
        print(f"  NOTE: {n_before - len(pivot)} subject(s) dropped (missing one context).")

    c1 = pivot["context_1"]
    c2 = pivot["context_2"]

    stat, p = ttest_rel(c1, c2)
    print("\n--- Paired t-test: context_1 vs context_2 ---")
    print(f"  N = {len(c1)}")
    print(f"  Mean context_1 = {c1.mean():.3f}  |  Mean context_2 = {c2.mean():.3f}")
    print(f"  t = {stat:.4f}")
    print(f"  p = {p:.4f}")

    # Plot using the long-format data (cleaner for seaborn)
    fig, ax = plt.subplots()
    sns.boxplot(data=subject_context, x="context", y="grade", ax=ax)
    sns.stripplot(data=subject_context, x="context", y="grade",
                  color="black", alpha=0.5, ax=ax)
    ax.set_title("Ratings by Context")
    plt.tight_layout()
    plt.savefig("context_ttest.png", dpi=150)
    plt.show()


# ===============================
# 5. MIXED EFFECT MODEL  (BUG FIX)
# ===============================

def mixed_effect_context(data: pd.DataFrame):
    """
    LMM: grade ~ context, random intercept per subject,
    random slope for root transposition within subject.

    BUG FIX: vc_formula key must match an existing column name.
    'transposition' does not exist — the column is 'root'.
    """
    model = smf.mixedlm(
        "grade ~ context",
        data,
        groups=data["subject"],
        vc_formula={"root": "0 + C(root)"}   # ← was "transposition"
    )
    result = model.fit(reml=True)

    print("\n--- Mixed model: grade ~ context ---")
    print(result.summary())
    return result


# ===============================
# 6. MIXED MODEL WITH GOLD-MSI  (BUG FIX)
# ===============================

def mixed_effect_goldmsi(data: pd.DataFrame):
    """
    LMM: grade ~ context + gold_msi.
    Same vc_formula fix as above.
    """
    # Drop rows where gold_msi is missing so the model doesn't silently drop them
    d = data.dropna(subset=["gold_msi"])
    if len(d) < len(data):
        print(f"  NOTE: {len(data) - len(d)} rows dropped (missing gold_msi).")

    model = smf.mixedlm(
        "grade ~ context + gold_msi",
        d,
        groups=d["subject"],
        vc_formula={"root": "0 + C(root)"}   # ← was "transposition"
    )
    result = model.fit(reml=True)

    print("\n--- Mixed model: grade ~ context + gold_msi ---")
    print(result.summary())
    return result


# ===============================
# 7. CORRELATION RANDOM EFFECTS  
# ===============================

def correlate_random_effects(result, data: pd.DataFrame):
    """
    Correlate subject-level random intercepts with Gold-MSI score.

    """
    re = result.random_effects   # dict: subject → pd.Series

    records = []
    for subj, effects in re.items():
        # 'Group' is the key statsmodels uses for the random intercept
        intercept = effects.get("Group", effects.iloc[0])
        records.append({"subject": subj, "random_intercept": intercept})

    subject_effects = pd.DataFrame(records)

    gold = data[["subject", "gold_msi"]].drop_duplicates()
    subject_effects = subject_effects.merge(gold, on="subject").dropna(subset=["gold_msi"])

    r, p = pearsonr(subject_effects["random_intercept"], subject_effects["gold_msi"])
    print("\n--- Correlation: random intercept vs Gold-MSI ---")
    print(f"  N = {len(subject_effects)}")
    print(f"  r = {r:.4f}")
    print(f"  p = {p:.4f}")

    fig, ax = plt.subplots()
    sns.regplot(data=subject_effects, x="gold_msi", y="random_intercept", ax=ax)
    ax.set_title("Random Subject Intercept vs Gold-MSI")
    plt.tight_layout()
    plt.savefig("random_effects_goldmsi.png", dpi=150)
    plt.show()


# ===============================
# 8. TRANSPOSITION EFFECT
# ===============================

def analyze_transposition(data: pd.DataFrame):
    """Bar plot of mean rating per root transposition."""
    transposition_means = data.groupby("root")["grade"].mean().reset_index()

    fig, ax = plt.subplots()
    sns.barplot(data=transposition_means, x="root", y="grade", ax=ax, errorbar='sd')
    ax.set_title("Mean rating per transposition (root)")
    plt.tight_layout()
    plt.savefig("transposition_means.png", dpi=150)
    plt.show()


# ===============================
# 9. ANOVA TRANSPOSITION
# ===============================

def anova_transposition(data: pd.DataFrame):
    """One-way ANOVA: does root transposition affect ratings?"""
    model = ols("grade ~ C(root)", data=data).fit()
    table = sm.stats.anova_lm(model, typ=2)   # Type II SS is more appropriate

    print("\n--- ANOVA: transposition (root) effect ---")
    print(table)


# ===============================
# 10. INTER-SUBJECT AGREEMENT
# ===============================

def participant_agreement(data: pd.DataFrame):
    """
    Intraclass correlation (ICC) as a measure of inter-subject agreement.
    Uses ICC(2,1) by default (two-way random, absolute agreement).
    """
    icc = pg.intraclass_corr(
        data=data,
        targets="chord progression name",
        raters="subject",
        ratings="grade",
        nan_policy="omit"
    )
    print("\n--- Inter-subject agreement (ICC) ---")
    print(icc.set_index("Type")[["ICC", "CI95%", "pval"]].to_string())


# ===============================
# MAIN PIPELINE
# ===============================

def main():
    data_path          = "data"
    questionnaire_path = "Questionnaire/gms_full_scoring_template_en.xls"

    data = load_behavioral_data(data_path)
    data = parse_stimuli(data)
    data = load_gold_msi(data, questionnaire_path)

    data.to_csv("aggregated_data.csv", index=False)   # index=False avoids unnamed col
    print(f"\nData shape: {data.shape}")
    print(data.head())

    context_ttest(data)

    result  = mixed_effect_context(data)
    result2 = mixed_effect_goldmsi(data)

    correlate_random_effects(result, data)

    analyze_transposition(data)
    anova_transposition(data)

    participant_agreement(data)


if __name__ == "__main__":
    main()