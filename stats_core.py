"""Pure statistics logic for the Interactive Statistics Lab (no Streamlit imports)."""

from __future__ import annotations

from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ALPHA = 0.05
TEMPLATE_TITLE = "10 000 timmar"

NUMERIC_COLS = ["IMDb_Votes", "IMDb_Score", "Duration", "Release_Year"]
CATEGORICAL_COLS = ["Format", "Origin", "Release_Era", "Target_Age_Tier"]
ANALYSIS_COLS = CATEGORICAL_COLS + ["Release_Year", "Duration", "IMDb_Score", "IMDb_Votes"]
ALL_COLS = ["Title"] + ANALYSIS_COLS

LEVEL_ORDER = {
    "Format": ["Movie", "TV_Show"],
    "Origin": ["Domestic_US", "International"],
    "Release_Era": ["Legacy_Pre_2018", "Modern_2018_Plus"],
    "Target_Age_Tier": ["Family", "Teen", "Mature"],
}

LABELS = {
    "IMDb_Score": "IMDb score",
    "IMDb_Votes": "IMDb vote count",
    "Duration": "duration (minutes)",
    "Release_Year": "release year",
}

# Variable choices per test (first entry is each dropdown's default).
TEST_VALUE_COLS = ["IMDb_Score", "Duration", "IMDb_Votes"]
T_TEST_GROUPS = ["Origin", "Format", "Release_Era"]
ANOVA_GROUPS = ["Target_Age_Tier"]
CHI_ROW_COLS = ["Format", "Origin", "Release_Era"]
CHI_COL_COLS = ["Target_Age_Tier", "Origin", "Format"]

# Duration means different things per format (movie length vs. episode length), so mixed-format
# comparisons of Duration are confounded by Format. Tabs 4-5 let the user analyse one format at a time.
FORMAT_SUBSETS = {"All titles": None, "Movies only": "Movie", "TV Shows only": "TV_Show"}
SUBSET_HELP = "Duration is movie runtime vs. TV episode length; analyse one format to avoid comparing the two."

DATA_DIR = Path(__file__).parent / "data"
DEFAULT_FILES = ["netflix_content_strategy_data.xlsx", "netflix_clean.csv"]


# --------------------------------------------------------------------------- data

def make_fallback_data(n: int = 300, seed: int = 42) -> pd.DataFrame:
    """Realistic stratified demo dataset so every tab works before real data is loaded."""
    np.random.seed(seed)
    fmt = np.array(["Movie"] * (n * 6 // 10) + ["TV_Show"] * (n - n * 6 // 10))
    np.random.shuffle(fmt)
    origin = np.where(np.arange(n) % 2 == 0, "Domestic_US", "International")
    np.random.shuffle(origin)

    # Age tier depends on format (TV shows lean Mature) -> chi-square association to discover.
    tiers = np.array(LEVEL_ORDER["Target_Age_Tier"])
    age = np.where(
        fmt == "Movie",
        np.random.choice(tiers, n, p=[0.35, 0.30, 0.35]),
        np.random.choice(tiers, n, p=[0.15, 0.25, 0.60]),
    )

    year = np.random.randint(2008, 2025, n)
    era = np.where(year < 2018, "Legacy_Pre_2018", "Modern_2018_Plus")

    runtime = np.where(
        fmt == "Movie", np.random.normal(108, 18, n), np.random.normal(46, 12, n)
    ).clip(20, 200).round().astype(int)

    tier_effect = pd.Series(age).map({"Family": -0.25, "Teen": 0.0, "Mature": 0.30}).to_numpy()
    origin_effect = np.where(origin == "International", 0.12, 0.0)
    score = (6.5 + tier_effect + origin_effect + np.random.normal(0, 0.85, n)).clip(1, 10).round(1)

    votes = np.random.lognormal(mean=10.3, sigma=1.1, size=n)
    votes = (votes * np.where(origin == "Domestic_US", 1.6, 1.0)).round().astype(int)

    return pd.DataFrame({
        "Title": [f"Demo Title {i:03d}" for i in range(1, n + 1)],
        "Format": fmt,
        "Origin": origin,
        "Release_Era": era,
        "Target_Age_Tier": age,
        "Release_Year": year,
        "Duration": runtime,
        "IMDb_Score": score,
        "IMDb_Votes": votes,
    })


# Text normalisation before numeric parsing: IMDb_Score uses decimal commas; the others may use
# thousands separators or stray spaces.
NUMERIC_CLEANUP = {
    "IMDb_Score": (",", "."),
    "IMDb_Votes": (r"[\s,]", ""),
    "Duration": (r"[\s,]", ""),
    "Release_Year": (r"[\s,]", ""),
}


def _to_numeric(raw: pd.Series, pattern: str, repl: str) -> tuple[pd.Series, int]:
    """Parse text to numbers; also return how many non-blank cells could not be read."""
    parsed = pd.to_numeric(raw.astype(str).str.replace(pattern, repl, regex=True).str.strip(), errors="coerce")
    had_value = raw.notna() & raw.astype(str).str.strip().ne("")
    return parsed, int((had_value & parsed.isna()).sum())


def clean_data(df: pd.DataFrame, report: dict | None = None) -> pd.DataFrame:
    """Apply the cleaning rules; if `report` is given, record what each step removed or could not read."""
    report = {} if report is None else report
    df = df.copy()
    df.columns = [str(c).strip() for c in df.columns]
    if "Title" not in df.columns:
        raise ValueError("Data must contain a 'Title' column.")
    report["rows_in"] = len(df)

    df.rename(columns={"Runtime_Mins": "Duration"}, inplace=True)
    df["Title"] = df["Title"].astype("string").str.strip()
    title = df["Title"].fillna("")
    blank, template = title.eq(""), title.eq(TEMPLATE_TITLE)
    report["blank_titles"] = int(blank.sum())
    report["template_rows"] = int(template.sum())
    df = df[~blank & ~template]
    before = len(df)
    df = df.drop_duplicates(subset=["Title"])
    report["duplicates"] = before - len(df)

    report["unreadable"] = {}
    for col, (pattern, repl) in NUMERIC_CLEANUP.items():
        if col in df.columns:
            df[col], report["unreadable"][col] = _to_numeric(df[col], pattern, repl)
    for col in CATEGORICAL_COLS:
        if col in df.columns:
            df[col] = df[col].astype("string").str.strip()

    if "Release_Era" not in df.columns and "Release_Year" in df.columns:
        df["Release_Era"] = np.where(df["Release_Year"] < 2018, "Legacy_Pre_2018", "Modern_2018_Plus")
        df.loc[df["Release_Year"].isna(), "Release_Era"] = pd.NA

    report["rows_out"] = len(df)
    ordered = [c for c in ALL_COLS if c in df.columns]
    extra = [c for c in df.columns if c not in ordered]
    return df[ordered + extra].reset_index(drop=True)


def load_data(source, name: str | None = None, report: dict | None = None) -> pd.DataFrame:
    """Load an .xlsx (all sheets concatenated) or .csv from a path or file-like object."""
    report = {} if report is None else report
    name = (name or str(source)).lower()
    if name.endswith((".xlsx", ".xls")):
        sheets = pd.read_excel(source, sheet_name=None)
        report["sheets"] = {str(k): len(v) for k, v in sheets.items()}
        raw = pd.concat(sheets.values(), ignore_index=True)
    elif name.endswith(".csv"):
        raw = pd.read_csv(source)
        report["sheets"] = {"csv": len(raw)}
    else:
        raise ValueError("Unsupported file type; expected .xlsx or .csv.")
    return clean_data(raw, report)


DEMO_SOURCE = "Demo data (300 simulated titles, seed 42)"

SAMPLING_NOTE = (
    "**Sampling limitation:** the titles were selected by the project team, not drawn at random from Netflix's "
    "full catalog, so results describe this sample and may not generalise to all Netflix content. The data are "
    "observational: the tests show associations between title characteristics, not cause and effect. "
    "IMDb scores and votes also reflect only users who chose to rate a title."
)


def demo_report(n: int = 300) -> dict:
    return {"simulated": True, "sheets": {"simulated": n}, "rows_in": n, "blank_titles": 0,
            "template_rows": 0, "duplicates": 0, "unreadable": {}, "rows_out": n}


def resolve_data(data_dir: Path | None = None) -> tuple[pd.DataFrame, str, dict]:
    """Load data/netflix_content_strategy_data.xlsx, else data/netflix_clean.csv, else demo data.

    Returns (dataframe, source label, data-quality report)."""
    data_dir = data_dir or DATA_DIR
    for fname in DEFAULT_FILES:
        path = data_dir / fname
        if path.exists():
            report = {"simulated": False}
            return load_data(path, report=report), f"Repository file: data/{fname}", report
    return make_fallback_data(), DEMO_SOURCE, demo_report()


def cleaning_log(source: str, report: dict) -> str:
    """Fixed-width text summary of the cleaning steps for the Overview panel."""
    sheets = ", ".join(f"{k}: {v}" for k, v in report.get("sheets", {}).items())
    unread = report.get("unreadable", {})
    lines = [
        f"{'Source':<26}{source}",
        f"{'Rows read':<26}{report.get('rows_in', 0):>6}   ({sheets})",
        f"{'Blank titles removed':<26}{report.get('blank_titles', 0):>6}",
        f"{'Template rows removed':<26}{report.get('template_rows', 0):>6}   (Title = \"{TEMPLATE_TITLE}\")",
        f"{'Duplicate titles removed':<26}{report.get('duplicates', 0):>6}",
        f"{'Unreadable numeric values':<26}{sum(unread.values()):>6}"
        + (f"   ({', '.join(f'{k}: {v}' for k, v in unread.items())})" if unread else ""),
        f"{'Rows analysed (n)':<26}{report.get('rows_out', 0):>6}",
    ]
    return "\n".join(lines)


def subset_by_format(df: pd.DataFrame, subset: str) -> pd.DataFrame:
    """Restrict to one Format level ("Movies only" / "TV Shows only"); "All titles" returns df unchanged."""
    level = FORMAT_SUBSETS[subset]
    if level is None or "Format" not in df.columns:
        return df
    return df[df["Format"].astype(str) == level]


def subset_options(group: str, columns) -> list[str]:
    """Content Subset choices; only 'All titles' when grouping by Format itself or Format is absent."""
    if group == "Format" or "Format" not in columns:
        return ["All titles"]
    return list(FORMAT_SUBSETS)


def variable_type(col: str) -> str:
    return "Numeric" if col in NUMERIC_COLS else "Categorical" if col in CATEGORICAL_COLS else "Identifier"


def duration_caveat(value: str, group: str, subset: str) -> str:
    """Warning when a Duration comparison mixes movie runtimes with TV episode lengths."""
    if value != "Duration" or FORMAT_SUBSETS.get(subset) is not None:
        return ""
    if group == "Format":
        return ("**Duration is not comparable across formats.** Movie duration is the full runtime while TV "
                "duration is per-episode length, so a significant difference here is expected by definition "
                "and says nothing about content strategy.")
    return ("**Duration mixes movies and TV shows.** Movie runtimes are much longer than TV episode lengths, "
            f"so any difference across {group} may simply reflect a different Movie/TV mix in each group. "
            "Use *Content Subset* to analyse Movies only or TV Shows only.")


def ordered_levels(series: pd.Series, col: str) -> list[str]:
    present = [str(v) for v in series.dropna().unique()]
    known = [lv for lv in LEVEL_ORDER.get(col, []) if lv in present]
    return known + sorted(lv for lv in present if lv not in known)


# ------------------------------------------------------------------ descriptives

def describe_numeric(s: pd.Series) -> dict:
    s = pd.to_numeric(s, errors="coerce").dropna()
    q1, q3 = s.quantile([0.25, 0.75])
    return {"n": int(s.size), "mean": s.mean(), "median": s.median(), "sd": s.std(ddof=1),
            "var": s.var(ddof=1), "iqr": q3 - q1, "min": s.min(), "max": s.max()}


def describe_categorical(s: pd.Series, col: str) -> pd.DataFrame:
    s = s.dropna().astype(str)
    counts = s.value_counts().reindex(ordered_levels(s, col))
    return pd.DataFrame({"Count": counts, "Percent": (counts / counts.sum() * 100).round(1)})


def moments(s: pd.Series) -> dict:
    d = describe_numeric(s)
    s = pd.to_numeric(s, errors="coerce").dropna()
    d["skew"] = float(stats.skew(s)) if s.size > 2 else float("nan")
    d["kurt"] = float(stats.kurtosis(s, fisher=True)) if s.size > 3 else float("nan")
    return d


def interpret_moments(m: dict, var: str) -> str:
    sk, ku, n = m["skew"], m["kurt"], m["n"]
    if abs(sk) < 0.5:
        shape = "approximately symmetric (Mean ≈ Median)"
    elif sk > 0:
        shape = f"{'strongly ' if sk >= 1 else 'moderately '}right-skewed (Mean > Median, long upper tail)"
    else:
        shape = f"{'strongly ' if sk <= -1 else 'moderately '}left-skewed (Mean < Median, long lower tail)"
    if ku > 1:
        tails = "heavy tails / sharp peak (leptokurtic, more extreme values than a normal curve)"
    elif ku < -1:
        tails = "light tails / flat peak (platykurtic, fewer extremes than a normal curve)"
    else:
        tails = "tail weight close to a normal curve (mesokurtic)"
    clt = (f"sample size n = {n} ≥ 30 satisfies the Central Limit Theorem, so the sampling distribution "
           "of the mean is approximately normal and t-tests / ANOVA on means are reasonable."
           if n >= 30 else
           f"sample size n = {n} < 30, so normality of the sampling distribution cannot be assumed via the CLT; "
           "interpret mean-based tests with caution.")
    extra = ""
    if abs(sk) >= 1:
        extra = (" Because of the strong skew, the Median is a more robust summary of a 'typical' title "
                 "than the Mean.")
    return f"The {LABELS.get(var, var)} distribution is {shape} with {tails}; {clt}{extra}"


# ---------------------------------------------------------------------- tests

P_FLOOR = 2.2e-16  # R's display floor for p-values


def _p_parts(p: float) -> tuple[str, str]:
    """('<', '2.2e-16') below the floor, else ('=', '0.0123')."""
    return ("<", f"{P_FLOOR:g}") if p < P_FLOOR else ("=", f"{p:.4g}")


def _fmt_p(p: float) -> str:
    """Bare p-value for table columns and R's "p-value: ..." line."""
    op, val = _p_parts(p)
    return f"< {val}" if op == "<" else val


def _p_text(p: float, label: str = "p") -> str:
    """'p = 0.0123' or 'p < 2.2e-16' (never 'p = < 2.2e-16')."""
    op, val = _p_parts(p)
    return f"{label} {op} {val}"


def _p_vs_alpha(p: float) -> str:
    """p-value compared with alpha: 'p = 0.0123 < 0.05', 'p = 0.31 ≥ 0.05', or just 'p < 2.2e-16'."""
    if _p_parts(p)[0] == "<":
        return _p_text(p)
    return f"{_p_text(p)} {'<' if p < ALPHA else '≥'} {ALPHA}"


def _decision(p: float) -> str:
    return "Reject H0" if p < ALPHA else "Fail to Reject H0"


def _groups(df: pd.DataFrame, group: str, value: str, min_n: int = 0) -> tuple[list[str], list[np.ndarray]]:
    """Split `value` by `group` level (in LEVEL_ORDER order), keeping levels with at least `min_n` values."""
    sub = df[[group, value]].copy()
    sub[value] = pd.to_numeric(sub[value], errors="coerce")
    sub = sub.dropna()
    labels = sub[group].astype(str)
    pairs = [(lv, sub.loc[labels == lv, value].to_numpy(float)) for lv in ordered_levels(labels, group)]
    pairs = [(lv, d) for lv, d in pairs if d.size >= min_n]
    return [lv for lv, _ in pairs], [d for _, d in pairs]


def _group_rows(levels: list[str], data: list[np.ndarray], header: tuple[str, str] = ("mean", "sd")) -> str:
    """R-style 'group  n  mean  sd' summary lines."""
    rows = [f"  {'group':<20}{'n':>6}{header[0]:>14}{header[1]:>12}"]
    rows += [f"  {lv:<20}{d.size:>6}{d.mean():>14.4f}{d.std(ddof=1):>12.4f}" for lv, d in zip(levels, data)]
    return "\n".join(rows)


def welch_t_test(df: pd.DataFrame, group: str, value: str) -> dict:
    levels, data = _groups(df, group, value)
    if len(levels) != 2:
        raise ValueError(f"'{group}' must have exactly 2 levels (found {len(levels)}).")
    a, b = data
    if min(a.size, b.size) < 2:
        raise ValueError("Each group needs at least 2 observations.")
    res = stats.ttest_ind(a, b, equal_var=False)
    ci = res.confidence_interval(1 - ALPHA)
    r = {"levels": levels, "means": (a.mean(), b.mean()), "t": float(res.statistic), "df": float(res.df),
         "p": float(res.pvalue), "ci": (float(ci.low), float(ci.high)), "group": group, "value": value}
    r["decision"] = _decision(r["p"])
    r["text"] = (
        "        Welch Two-Sample t-Test\n\n"
        f"data:  {value} by {group}  ({levels[0]} vs. {levels[1]})\n\n"
        f"H0: mu[{levels[0]}] - mu[{levels[1]}] = 0\n"
        f"Ha: mu[{levels[0]}] - mu[{levels[1]}] != 0   (two-sided, alpha = {ALPHA})\n\n"
        f"t = {r['t']:.4f}, df = {r['df']:.2f}, {_p_text(r['p'], 'p-value')}\n"
        f"95 percent confidence interval for the difference in means:\n"
        f"  {r['ci'][0]:.4f}  {r['ci'][1]:.4f}\n"
        f"sample estimates:\n{_group_rows(levels, data)}\n\n"
        f"Decision (alpha = {ALPHA}): {r['decision']}"
    )
    return r


def interpret_t_test(r: dict) -> str:
    g1, g2 = r["levels"]
    m1, m2 = r["means"]
    var = LABELS.get(r["value"], r["value"])
    hi, lo = (g1, g2) if m1 > m2 else (g2, g1)
    if r["p"] < ALPHA:
        return (f"**{r['decision']}** ({_p_vs_alpha(r['p'])}). The mean {var} differs significantly "
                f"between {g1} ({m1:,.2f}) and {g2} ({m2:,.2f}); the 95% CI for the difference "
                f"[{r['ci'][0]:,.2f}, {r['ci'][1]:,.2f}] excludes 0.\n\n"
                f"**Netflix content-budget takeaway:** {hi} titles deliver a measurably higher {var}. "
                f"If {var} is a priority KPI, tilt acquisition and production budget toward {hi} content, "
                f"while reviewing what drives the gap for {lo} titles before cutting their spend.")
    return (f"**{r['decision']}** ({_p_vs_alpha(r['p'])}). There is no statistically significant "
            f"difference in mean {var} between {g1} ({m1:,.2f}) and {g2} ({m2:,.2f}); the 95% CI "
            f"[{r['ci'][0]:,.2f}, {r['ci'][1]:,.2f}] contains 0.\n\n"
            f"**Netflix content-budget takeaway:** {r['group']} alone does not justify shifting budget on the "
            f"basis of {var}. Allocate between {g1} and {g2} using other criteria (cost per title, "
            f"subscriber reach, catalog gaps).")


def one_way_anova(df: pd.DataFrame, group: str, value: str) -> dict:
    levels, data = _groups(df, group, value, min_n=2)
    if len(levels) < 3:
        raise ValueError(f"'{group}' needs at least 3 levels with 2+ observations each.")
    res = stats.f_oneway(*data)
    allv = np.concatenate(data)
    grand = allv.mean()
    ssb = sum(d.size * (d.mean() - grand) ** 2 for d in data)
    ssw = sum(((d - d.mean()) ** 2).sum() for d in data)
    dfb, dfw = len(data) - 1, allv.size - len(data)
    msb, msw = ssb / dfb, ssw / dfw
    summary = pd.DataFrame({"n": [d.size for d in data], "Mean": [d.mean() for d in data],
                            "SD": [d.std(ddof=1) for d in data]}, index=levels)
    r = {"levels": levels, "F": float(res.statistic), "p": float(res.pvalue), "ssb": ssb, "ssw": ssw,
         "msb": msb, "msw": msw, "summary": summary,
         "group": group, "value": value}
    r["decision"] = _decision(r["p"])
    w = max(12, len(group) + 2)
    table = (
        f"{'':<{w}}{'Df':>6}{'Sum Sq':>16}{'Mean Sq':>16}{'F value':>10}{'Pr(>F)':>12}\n"
        f"{group:<{w}}{dfb:>6}{ssb:>16.4f}{msb:>16.4f}{r['F']:>10.4f}{_fmt_p(r['p']):>12}\n"
        f"{'Residuals':<{w}}{dfw:>6}{ssw:>16.4f}{msw:>16.4f}"
    )
    r["text"] = (
        "        One-Way Analysis of Variance\n\n"
        f"data:  {value} ~ {group}\n\n"
        f"H0: " + " = ".join(f"mu[{lv}]" for lv in levels) + "\n"
        "Ha: at least one group mean differs\n\n"
        f"{table}\n\n"
        f"Group summary:\n{_group_rows(levels, data, ('Mean', 'SD'))}\n\n"
        f"Decision (alpha = {ALPHA}): {r['decision']}"
    )
    return r


def interpret_anova(r: dict, tukey: dict | None = None) -> str:
    var = LABELS.get(r["value"], r["value"])
    s = r["summary"].sort_values("Mean", ascending=False)
    top, bottom = s.index[0], s.index[-1]
    k = len(r["levels"])
    m = k * (k - 1) // 2
    inflation = 1 - (1 - ALPHA) ** m
    why = (f"\n\n**Why ANOVA instead of multiple t-tests?** Comparing {k} groups pairwise needs {m} t-tests; "
           f"at α = {ALPHA} each, the family-wise chance of at least one false positive (Type I error) "
           f"inflates to 1 − (1 − {ALPHA})^{m} ≈ {inflation:.1%}. A single F-test keeps the overall "
           f"Type I error rate at {ALPHA:.0%}.")
    if r["p"] < ALPHA:
        head = (f"**{r['decision']}** (F = {r['F']:.3f}, {_p_vs_alpha(r['p'])}). Mean {var} is not the "
                f"same across all {r['group']} levels; {top} is highest ({s.loc[top, 'Mean']:,.2f}) and "
                f"{bottom} lowest ({s.loc[bottom, 'Mean']:,.2f}).")
        if tukey is None:
            return (head + why + "\n\n**Netflix demographic investment recommendation:** prioritise "
                    f"{top}-targeted content when {var} is the goal, after post-hoc comparisons (Tukey HSD) "
                    "confirm which specific pairs differ.")
        t = tukey["table"]
        sig, nonsig = t[t["Significant"]], t[~t["Significant"]]
        post = ("\n\n**Tukey HSD post-hoc:** significant pairs: "
                + (", ".join(f"{c} ({d:+,.2f})" for c, d in zip(sig["Comparison"], sig["diff"])) or "none")
                + "; not significant: " + (", ".join(nonsig["Comparison"]) or "none") + ".")
        top_pairs = t[(t["a"] == top) | (t["b"] == top)]
        tied = top_pairs[~top_pairs["Significant"]]
        ties = sorted({lv for lv in list(tied["a"]) + list(tied["b"]) if lv != top})
        if not ties:
            rec = (f"{top} titles score significantly higher on {var} than every other tier, so prioritise "
                   f"{top}-targeted content when {var} is the goal.")
        else:
            rec = (f"{top} has the highest mean, but it is not significantly different from {', '.join(ties)}, "
                   f"so treat {' and '.join([top] + ties)} as equally strong on {var} and choose between them "
                   "on cost and audience reach.")
        if bottom not in ties:
            rec += f" Review the {bottom} budget, which trails {top} significantly."
        return head + post + why + f"\n\n**Netflix demographic investment recommendation:** {rec}"
    return (f"**{r['decision']}** (F = {r['F']:.3f}, {_p_vs_alpha(r['p'])}). There is no significant "
            f"difference in mean {var} across {', '.join(r['levels'])}.{why}\n\n"
            f"**Netflix demographic investment recommendation:** audience tier does not drive {var}, so "
            f"demographic budget can be balanced on strategic grounds (subscriber growth, retention, "
            f"licensing cost) rather than expected {var}.")


def chi_square(df: pd.DataFrame, row: str, col: str) -> dict:
    if row == col:
        raise ValueError("Choose two different variables for the row and column.")
    sub = df[[row, col]].dropna().astype(str)
    obs = pd.crosstab(sub[row], sub[col])
    obs = obs.reindex(index=ordered_levels(sub[row], row), columns=ordered_levels(sub[col], col))
    if obs.shape[0] < 2 or obs.shape[1] < 2:
        raise ValueError("Each variable needs at least 2 observed levels.")
    chi2, p, dof, exp = stats.chi2_contingency(obs.to_numpy(), correction=False)
    expected = pd.DataFrame(exp, index=obs.index, columns=obs.columns)
    min_e = float(exp.min())
    valid = bool(min_e >= 5)
    n = int(obs.to_numpy().sum())
    cramers_v = float(stats.contingency.association(obs.to_numpy(), method="cramer", correction=False))
    r = {"observed": obs, "expected": expected, "row_prop": obs.div(obs.sum(axis=1), axis=0),
         "chi2": float(chi2), "p": float(p), "df": int(dof), "min_expected": min_e, "valid": valid,
         "cramers_v": cramers_v, "row": row, "col": col}
    r["decision"] = _decision(r["p"])
    r["text"] = (
        "        Pearson's Chi-Square Test of Independence\n\n"
        f"data:  {row} x {col}  (n = {n}, {obs.shape[0]} x {obs.shape[1]} table)\n\n"
        f"H0: {row} and {col} are independent\n"
        f"Ha: {row} and {col} are associated (not independent)\n\n"
        f"X-squared = {chi2:.4f}, df = {dof}, {_p_text(p, 'p-value')}\n"
        f"Cramer's V = {cramers_v:.4f}\n\n"
        f"Assumption check: all expected counts E_ij >= 5 ... "
        f"{'PASSED' if valid else 'FAILED'} (min E_ij = {min_e:.2f})\n\n"
        f"Decision (alpha = {ALPHA}): {r['decision']}"
    )
    return r


def interpret_chi_square(r: dict) -> str:
    row, col = r["row"], r["col"]
    caveat = ("" if r["valid"] else
              f"\n\n⚠️ At least one expected count is below 5 (min = {r['min_expected']:.2f}), so the "
              "chi-square approximation may be unreliable; consider merging sparse categories or "
              "Fisher's exact test.")
    if r["p"] < ALPHA:
        prop = r["row_prop"]
        resid = (r["observed"] - r["expected"]) / np.sqrt(r["expected"])
        i, j = np.unravel_index(np.nanargmax(resid.to_numpy()), resid.shape)
        ri, cj = resid.index[i], resid.columns[j]
        strength = ("weak" if r["cramers_v"] < 0.3 else "moderate" if r["cramers_v"] < 0.5 else "strong")
        return (f"**{r['decision']}** (X² = {r['chi2']:.3f}, df = {r['df']}, {_p_vs_alpha(r['p'])}). "
                f"{row} and {col} are associated ({strength} association, Cramér's V = {r['cramers_v']:.3f}). "
                f"The largest over-representation is {ri} × {cj}: {prop.loc[ri, cj]:.1%} of {ri} titles are "
                f"{cj}, more than expected under independence.\n\n"
                f"**Netflix portfolio balance:** the {col} mix is not the same across {row} categories. "
                f"Portfolio planning should treat these dimensions jointly — e.g. if gaps in {cj} content "
                f"exist for other {row} groups, commission deliberately to rebalance the catalog."
                f"{caveat}")
    return (f"**{r['decision']}** (X² = {r['chi2']:.3f}, df = {r['df']}, {_p_vs_alpha(r['p'])}). "
            f"There is no evidence of an association between {row} and {col}; the {col} mix is "
            f"similar across all {row} categories.\n\n"
            f"**Netflix portfolio balance:** the catalog is already balanced on these two dimensions, so "
            f"{row} and {col} decisions can be planned independently.{caveat}")


# ------------------------------------------------------------------- post-hoc

def tukey_hsd(df: pd.DataFrame, group: str, value: str) -> dict:
    """Tukey HSD pairwise comparisons (R TukeyHSD-style), 95% family-wise confidence level."""
    levels, data = _groups(df, group, value, min_n=2)
    if len(levels) < 2:
        raise ValueError(f"'{group}' needs at least 2 levels with 2+ observations each.")
    res = stats.tukey_hsd(*data)
    ci = res.confidence_interval(1 - ALPHA)
    rows = []
    for i, j in combinations(range(len(levels)), 2):
        # scipy's [j, i] entries describe mean_j - mean_i, matching R's "j-i" label.
        rows.append({"Comparison": f"{levels[j]}-{levels[i]}", "a": levels[j], "b": levels[i],
                     "diff": float(res.statistic[j, i]), "lwr": float(ci.low[j, i]),
                     "upr": float(ci.high[j, i]), "p adj": float(res.pvalue[j, i])})
    table = pd.DataFrame(rows)
    table["Significant"] = table["p adj"] < ALPHA
    w = max(14, int(table["Comparison"].str.len().max()) + 2)
    body = "\n".join(
        f"{r['Comparison']:<{w}}{r['diff']:>11.4f}{r['lwr']:>11.4f}{r['upr']:>11.4f}{_fmt_p(r['p adj']):>11}"
        f"{'  *' if r['Significant'] else ''}" for _, r in table.iterrows())
    text = (
        "  Tukey multiple comparisons of means\n"
        f"    {1 - ALPHA:.0%} family-wise confidence level\n\n"
        f"Fit: aov(formula = {value} ~ {group})\n\n"
        f"${group}\n"
        f"{'':<{w}}{'diff':>11}{'lwr':>11}{'upr':>11}{'p adj':>11}\n{body}\n\n"
        f"* = pair differs significantly (p adj < {ALPHA})"
    )
    return {"table": table, "text": text}


# ----------------------------------------------------------------- regression

REGRESSION_PREDICTORS = ["Format", "Origin", "Target_Age_Tier", "Release_Era"]


def _stars(p: float) -> str:
    return "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else "." if p < 0.1 else ""


def ols_regression(df: pd.DataFrame, outcome: str, predictors: list[str]) -> dict:
    """Multiple linear regression (OLS) of a numeric outcome on categorical predictors (dummy coded)."""
    predictors = [p for p in predictors if p in df.columns and p != outcome]
    if not predictors:
        raise ValueError("Select at least one predictor.")
    sub = df[[outcome] + predictors].copy()
    sub[outcome] = pd.to_numeric(sub[outcome], errors="coerce")
    sub = sub.dropna()

    cols, names, terms, refs, dropped = [np.ones(len(sub))], ["(Intercept)"], [(None, None)], {}, []
    for p in predictors:
        levels = ordered_levels(sub[p], p)
        if len(levels) < 2:
            dropped.append(p)
            continue
        refs[p] = levels[0]
        s = sub[p].astype(str)
        for lv in levels[1:]:
            cols.append((s == lv).to_numpy(float))
            names.append(f"{p}{lv}")
            terms.append((p, lv))
    if len(names) == 1:
        raise ValueError("No selected predictor has 2 or more observed levels.")
    X, y = np.column_stack(cols), sub[outcome].to_numpy(float)
    n, k = X.shape
    if n <= k:
        raise ValueError(f"Too few complete observations (n = {n}) for {k} coefficients.")

    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    resid = y - X @ beta
    dfres = n - k
    sse = float(resid @ resid)
    sigma2 = sse / dfres
    se = np.sqrt(np.diag(sigma2 * np.linalg.pinv(X.T @ X)))
    tval = beta / se
    pval = 2 * stats.t.sf(np.abs(tval), dfres)
    tcrit = stats.t.ppf(1 - ALPHA / 2, dfres)
    sst = float(((y - y.mean()) ** 2).sum())
    r2 = 1 - sse / sst
    adj_r2 = 1 - (1 - r2) * (n - 1) / dfres
    dfm = k - 1
    F = ((sst - sse) / dfm) / sigma2
    pF = float(stats.f.sf(F, dfm, dfres))

    coef = pd.DataFrame({"Estimate": beta, "Std. Error": se, "t value": tval, "Pr(>|t|)": pval,
                         "lwr": beta - tcrit * se, "upr": beta + tcrit * se,
                         "predictor": [t[0] for t in terms], "level": [t[1] for t in terms]}, index=names)
    r = {"coef": coef, "outcome": outcome, "refs": refs, "n": n, "df_resid": dfres,
         "r2": r2, "adj_r2": adj_r2, "F": float(F), "p": pF}
    r["decision"] = _decision(pF)

    w = max(14, max(len(nm) for nm in names) + 2)
    rows = "\n".join(
        f"{nm:<{w}}{c['Estimate']:>11.4f}{c['Std. Error']:>12.4f}{c['t value']:>9.3f}"
        f"{_fmt_p(c['Pr(>|t|)']):>11} {_stars(c['Pr(>|t|)'])}" for nm, c in coef.iterrows())
    ref_txt = ", ".join(f"{p} = {lv}" for p, lv in refs.items())
    r["text"] = (
        "        Multiple Linear Regression (OLS)\n\n"
        f"Call:\nlm(formula = {outcome} ~ {' + '.join(refs)})\n\n"
        f"Reference levels: {ref_txt}\n"
        + (f"Dropped (fewer than 2 levels): {', '.join(dropped)}\n" if dropped else "")
        + "\nCoefficients:\n"
        f"{'':<{w}}{'Estimate':>11}{'Std. Error':>12}{'t value':>9}{'Pr(>|t|)':>11}\n{rows}\n---\n"
        "Signif. codes:  0 '***' 0.001 '**' 0.01 '*' 0.05 '.' 0.1 ' ' 1\n\n"
        f"Residual standard error: {np.sqrt(sigma2):.4f} on {dfres} degrees of freedom  (n = {n})\n"
        f"Multiple R-squared:  {r2:.4f},  Adjusted R-squared:  {adj_r2:.4f}\n"
        f"F-statistic: {F:.3f} on {dfm} and {dfres} DF,  p-value: {_fmt_p(pF)}\n\n"
        f"Decision (alpha = {ALPHA}, overall F-test): {r['decision']}"
    )
    return r


def interpret_regression(r: dict) -> str:
    var = LABELS.get(r["outcome"], r["outcome"])
    terms = r["coef"].drop(index="(Intercept)")
    sig = terms[terms["Pr(>|t|)"] < ALPHA]
    nonsig = sorted(set(terms["predictor"]) - set(sig["predictor"]))
    head = (f"**{r['decision']}** (F = {r['F']:.3f}, {_p_vs_alpha(r['p'])}). "
            f"Together, {', '.join(r['refs'])} explain "
            f"**{r['r2']:.1%}** of the variation in {var} (adjusted R² = {r['adj_r2']:.1%}, n = {r['n']}).")
    if len(sig):
        effects = "\n".join(
            f"- Holding the other variables constant, **{t['level']}** titles are "
            f"{abs(t['Estimate']):,.2f} {'higher' if t['Estimate'] > 0 else 'lower'} on {var} than "
            f"**{r['refs'][t['predictor']]}** titles ({_p_text(t['Pr(>|t|)'])}, "
            f"95% CI [{t['lwr']:,.2f}, {t['upr']:,.2f}])."
            for _, t in sig.iterrows())
        body = f"\n\n**Effects that survive adjustment:**\n{effects}"
    else:
        body = "\n\nNo single predictor has a significant effect once the others are held constant."
    if nonsig:
        body += f"\n\nNo significant independent effect for: {', '.join(nonsig)}."
    return (head + body +
            "\n\n**Why this matters:** a t-test or ANOVA looks at one variable at a time, so a difference there "
            "can really be caused by another variable (e.g. Duration could differ by Age Tier only because "
            "Mature titles are more often TV shows). An effect that is significant in a single-variable test but not "
            "here was likely driven by the other variables. Because the titles are an observational sample, "
            "these are adjusted associations, not proof of cause and effect.\n\n"
            f"**Netflix takeaway:** base {var} decisions on the effects that remain significant here; treat the "
            "others as side effects of the catalog mix rather than levers to invest in.")


# ------------------------------------------------------------ research questions

RESEARCH_QUESTIONS = [
    {"id": "RQ1", "question": "Do Domestic_US and International titles differ in average IMDb score?",
     "hypotheses": "H0: μ(Domestic_US) = μ(International)  vs.  Ha: they differ",
     "test": "Welch two-sample t-test", "tab": "Two-Sample t-Test"},
    {"id": "RQ2", "question": "Does average IMDb score differ across the Family, Teen and Mature tiers?",
     "hypotheses": "H0: μ(Family) = μ(Teen) = μ(Mature)  vs.  Ha: at least one differs",
     "test": "One-way ANOVA + Tukey HSD", "tab": "One-Way ANOVA"},
    {"id": "RQ3", "question": "Is content Format (Movie vs. TV) associated with the target age tier?",
     "hypotheses": "H0: Format and Target_Age_Tier are independent  vs.  Ha: associated",
     "test": "Pearson chi-square test", "tab": "Chi-Square Test"},
    {"id": "RQ4", "question": "Does the Origin difference in IMDb score hold once Format, Age Tier and Era "
                              "are held constant?",
     "hypotheses": "H0: β(International) = 0 in the full model  vs.  Ha: β ≠ 0",
     "test": "Multiple regression (OLS)", "tab": "Multiple Regression"},
]


def answer_research_questions(df: pd.DataFrame) -> pd.DataFrame:
    """Run each research question's test on the current data and summarise the decision."""
    def rq1():
        r = welch_t_test(df, "Origin", "IMDb_Score")
        return f"{r['decision']} ({_p_text(r['p'])})"

    def rq2():
        r = one_way_anova(df, "Target_Age_Tier", "IMDb_Score")
        out = f"{r['decision']} ({_p_text(r['p'])})"
        if r["p"] < ALPHA:
            t = tukey_hsd(df, "Target_Age_Tier", "IMDb_Score")["table"]
            pairs = ", ".join(t.loc[t["Significant"], "Comparison"]) or "none"
            out += f"; Tukey: {pairs} differ"
        return out

    def rq3():
        r = chi_square(df, "Format", "Target_Age_Tier")
        return f"{r['decision']} ({_p_text(r['p'])}, Cramér's V = {r['cramers_v']:.2f})"

    def rq4():
        r = ols_regression(df, "IMDb_Score", REGRESSION_PREDICTORS)
        row = r["coef"][r["coef"]["predictor"] == "Origin"]
        if row.empty:
            raise ValueError("Origin has fewer than 2 levels.")
        b, p = float(row["Estimate"].iloc[0]), float(row["Pr(>|t|)"].iloc[0])
        return f"{_decision(p)} ({_p_text(p)}, adjusted difference = {b:+.2f})"

    rows = []
    for q, run in zip(RESEARCH_QUESTIONS, [rq1, rq2, rq3, rq4]):
        try:
            result = run()
        except (ValueError, KeyError):
            result = "Not testable with the current data"
        rows.append({"#": q["id"], "Business question": q["question"], "Hypotheses": q["hypotheses"],
                     "Test": q["test"], "Tab": q["tab"], "Result (α = 0.05)": result})
    return pd.DataFrame(rows)
