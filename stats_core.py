"""Pure statistics logic for the Interactive Statistics Lab (no Streamlit imports)."""

from __future__ import annotations

import datetime as dt
import warnings
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ALPHA = 0.05

NUMERIC_COLS = ["IMDb_Score", "IMDb_Votes", "Log_Votes", "Votes_Per_Year", "Duration", "Release_Year"]
CATEGORICAL_COLS = ["Format", "Target_Age_Tier", "Origin", "Release_Era"]
ANALYSIS_COLS = CATEGORICAL_COLS + NUMERIC_COLS
ALL_COLS = ["Title"] + ANALYSIS_COLS

LEVEL_ORDER = {
    "Format": ["Movie", "TV Show"],
    "Origin": ["US", "International"],
    "Release_Era": ["Legacy_Pre_2018", "Modern_2018_Plus"],
    "Target_Age_Tier": ["Family", "Teen", "Mature"],
}

LABELS = {
    "IMDb_Score": "IMDb score",
    "IMDb_Votes": "IMDb vote count",
    "Log_Votes": "log10 IMDb vote count",
    "Votes_Per_Year": "IMDb votes per year since release",
    "Duration": "duration (minutes)",
    "Release_Year": "release year",
}

# Variable choices per test (first entry is each dropdown's default).
TEST_VALUE_COLS = ["IMDb_Score", "Votes_Per_Year", "Log_Votes", "IMDb_Votes", "Duration"]
T_TEST_GROUPS = ["Origin", "Format", "Release_Era"]
ANOVA_GROUPS = ["Target_Age_Tier"]
CHI_ROW_COLS = ["Format", "Origin", "Release_Era"]
CHI_COL_COLS = ["Target_Age_Tier", "Origin", "Format"]

# Duration means different things per format (movie length vs. episode length), so mixed-format
# comparisons of Duration are confounded by Format. Tabs 4-5 let the user analyse one format at a time.
FORMAT_SUBSETS = {"All titles": None, "Movies only": "Movie", "TV Shows only": "TV Show"}
SUBSET_HELP = "Duration is movie runtime vs. TV episode length; analyse one format to avoid comparing the two."

DATA_DIR = Path(__file__).parent / "data"
DATA_FILE = "STA TP.xlsx"
DATA_SHEET = "Sayfa1"
COLUMN_RENAMES = {"Votes_per_ Year": "Votes_Per_Year", "Votes_per_Year": "Votes_Per_Year",
                  "Runtime_Mins": "Duration"}
STRING_COLS = ["Title", "Format", "Target_Age_Tier", "Origin"]


# --------------------------------------------------------------------------- data

# Text normalisation before numeric parsing: IMDb_Score may use decimal commas; the others may use
# thousands separators or stray spaces.
NUMERIC_CLEANUP = {
    "IMDb_Score": (",", "."),
    "IMDb_Votes": (r"[\s,]", ""),
    "Log_Votes": (",", "."),
    "Votes_Per_Year": (",", "."),
    "Duration": (r"[\s,]", ""),
    "Release_Year": (r"[\s,]", ""),
}


def _to_numeric(raw: pd.Series, pattern: str, repl: str) -> tuple[pd.Series, int]:
    """Parse text to numbers; also return how many non-blank cells could not be read."""
    if pd.api.types.is_numeric_dtype(raw):
        return raw.astype(float) if raw.isna().any() else raw, 0
    parsed = pd.to_numeric(raw.astype(str).str.replace(pattern, repl, regex=True).str.strip(), errors="coerce")
    had_value = raw.notna() & raw.astype(str).str.strip().ne("")
    return parsed, int((had_value & parsed.isna()).sum())


def _title_text(v):
    """Excel turns titles such as '23:59' into times; show them as typed rather than '23:59:00'."""
    if isinstance(v, (dt.time, dt.datetime)):
        return v.strftime("%H:%M") if isinstance(v, dt.time) else v.strftime("%Y-%m-%d")
    return v


def clean_data(df: pd.DataFrame, report: dict | None = None) -> pd.DataFrame:
    """Apply the cleaning rules; if `report` is given, record what each step changed or removed."""
    report = {} if report is None else report
    df = df.copy()
    df.columns = [str(c).strip() for c in df.columns]
    renames = {k: v for k, v in COLUMN_RENAMES.items() if k in df.columns and v not in df.columns}
    df = df.rename(columns=renames)
    report["renamed"] = renames
    if "Title" not in df.columns:
        raise ValueError("Data must contain a 'Title' column.")
    report["rows_in"] = len(df)

    # 1. Strip whitespace from the text columns.
    df["Title"] = df["Title"].map(_title_text)
    stripped = 0
    for col in [c for c in STRING_COLS if c in df.columns]:
        s = df[col].astype("string")
        clean = s.str.strip()
        stripped += int((s != clean).fillna(False).sum())
        df[col] = clean
    report["stripped"] = stripped

    title = df["Title"].fillna("")
    blank = title.eq("")
    report["blank_titles"] = int(blank.sum())
    df = df[~blank]

    # 2. Drop duplicate titles.
    before = len(df)
    df = df.drop_duplicates(subset=["Title"])
    report["duplicates"] = before - len(df)

    report["unreadable"] = {}
    for col, (pattern, repl) in NUMERIC_CLEANUP.items():
        if col in df.columns:
            df[col], report["unreadable"][col] = _to_numeric(df[col], pattern, repl)

    # 3. Derive Release_Era from Release_Year.
    if "Release_Year" in df.columns:
        era = np.where(df["Release_Year"] < 2018, "Legacy_Pre_2018", "Modern_2018_Plus")
        df["Release_Era"] = pd.Series(era, index=df.index, dtype="string").mask(df["Release_Year"].isna())

    report["rows_out"] = len(df)
    ordered = [c for c in ALL_COLS if c in df.columns]
    extra = [c for c in df.columns if c not in ordered]
    return df[ordered + extra].reset_index(drop=True)


def load_data(source, report: dict | None = None, sheet: str = DATA_SHEET) -> pd.DataFrame:
    """Read one sheet of the project workbook (path or file-like object) and clean it."""
    report = {} if report is None else report
    raw = pd.read_excel(source, sheet_name=sheet)
    report["sheets"] = {sheet: len(raw)}
    return clean_data(raw, report)


SAMPLING_NOTE = (
    "**Sampling limitation:** the titles were selected by the project team, not drawn at random from Netflix's "
    "full catalog, so results describe this sample and may not generalise to all Netflix content. The data are "
    "observational: the tests show associations between title characteristics, not cause and effect. "
    "IMDb scores and votes also reflect only users who chose to rate a title."
)


def resolve_data(data_dir: Path | None = None) -> tuple[pd.DataFrame, str, dict]:
    """Load data/STA TP.xlsx (sheet Sayfa1). Returns (dataframe, source label, cleaning report).

    There is no synthetic fallback: a missing file raises FileNotFoundError."""
    path = (data_dir or DATA_DIR) / DATA_FILE
    if not path.exists():
        raise FileNotFoundError(
            f"Dataset not found: expected 'data/{DATA_FILE}' (sheet '{DATA_SHEET}') at {path}. "
            f"Copy the team workbook into the data/ folder and restart the app.")
    report = {}
    return load_data(path, report), f"data/{DATA_FILE} (sheet {DATA_SHEET})", report


def cleaning_log(source: str, report: dict) -> str:
    """Fixed-width text summary of the cleaning steps for the Overview panel."""
    sheets = ", ".join(f"{k}: {v}" for k, v in report.get("sheets", {}).items())
    unread = {k: v for k, v in report.get("unreadable", {}).items() if v}
    renamed = ", ".join(f'"{k}" -> {v}' for k, v in report.get("renamed", {}).items()) or "none"
    lines = [
        f"{'Source':<28}{source}",
        f"{'Rows read':<28}{report.get('rows_in', 0):>6}   ({sheets})",
        f"{'Columns renamed':<28}{'':>6}   {renamed}",
        f"{'Text cells trimmed':<28}{report.get('stripped', 0):>6}   (Title, Format, Target_Age_Tier, Origin)",
        f"{'Blank titles removed':<28}{report.get('blank_titles', 0):>6}",
        f"{'Duplicate titles removed':<28}{report.get('duplicates', 0):>6}",
        f"{'Unreadable numeric values':<28}{sum(unread.values()):>6}"
        + (f"   ({', '.join(f'{k}: {v}' for k, v in unread.items())})" if unread else ""),
        f"{'Release_Era derived':<28}{'':>6}   Release_Year < 2018 -> Legacy_Pre_2018, else Modern_2018_Plus",
        f"{'Rows analysed (n)':<28}{report.get('rows_out', 0):>6}",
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


VARIABLE_NOTES = {
    "IMDb_Score": "IMDb_Score is the **quality** KPI on a bounded 1–10 scale. Bounded scales rarely have extreme "
                  "outliers, so the mean is a fair summary and mean-based tests work well.",
    "IMDb_Votes": "IMDb_Votes is **raw popularity**. A few viral or blockbuster titles collect hundreds of thousands "
                  "of votes while most collect a few thousand, so the mean is pulled far above the typical title. "
                  "Use the median, **Log_Votes** or **Votes_Per_Year** for comparisons.",
    "Log_Votes": "Log_Votes = log10(IMDb_Votes): 3 ≈ 1,000 votes, 4 ≈ 10,000, 5 ≈ 100,000. The log turns a 10x gap "
                 "into a 1-point gap, so it **compresses extreme viral outliers** and gives a near-symmetric shape "
                 "where the mean again describes the typical title. That makes t-tests and ANOVA on popularity "
                 "far more reliable.",
    "Votes_Per_Year": "Votes_Per_Year divides votes by years since release, an **age-adjusted demand** measure: a "
                      "2008 title has had many more years to collect votes than a 2024 title. It is still "
                      "right-skewed because viral hits stay viral, so medians are the safer summary.",
    "Duration": "Duration is the full runtime for movies but the **per-episode length** for TV shows, so the "
                "distribution mixes two populations (often two humps). Compare formats separately.",
    "Release_Year": "Release_Year mainly defines **Release_Era** (pre-2018 vs. 2018+). A left skew means the "
                    "sample leans toward recent titles.",
    "Format": "Format is the **Movie vs. TV Show** mix of the sampled catalog.",
    "Target_Age_Tier": "Target_Age_Tier is the **audience rating tier** used for demographic targeting.",
    "Origin": "Origin is the **licensing geography**: US vs. International productions.",
    "Release_Era": "Release_Era (derived from Release_Year) splits **library titles (pre-2018)** from **recent "
                   "releases (2018+)**.",
}


def _shape_word(sk: float) -> str:
    if abs(sk) < 0.5:
        return "roughly symmetric"
    return ("strongly " if abs(sk) >= 1 else "moderately ") + ("right-skewed" if sk > 0 else "left-skewed")


def variable_takeaways(df: pd.DataFrame, var: str) -> str:
    """'Key Takeaways & What This Means' bullets for the Variable Types tab."""
    bullets = [VARIABLE_NOTES.get(var, "")]
    if variable_type(var) == "Numeric":
        m = moments(df[var])
        s = pd.to_numeric(df[var], errors="coerce").dropna()
        q1, q3 = s.quantile([0.25, 0.75])
        hi_out = s > q3 + 1.5 * (q3 - q1)
        lo_out = s < q1 - 1.5 * (q3 - q1)
        gap = (m["mean"] - m["median"]) / abs(m["median"]) if m["median"] else float("nan")
        bullets.append(f"The distribution is **{_shape_word(m['skew'])}**: the mean ({m['mean']:,.2f}) is "
                       f"{abs(gap):.0%} {'above' if gap >= 0 else 'below'} the median ({m['median']:,.2f}). "
                       + ("The median is the better 'typical title' figure here." if abs(m['skew']) >= 1 else
                          "Mean and median tell a similar story, so the mean is a fair summary."))
        if hi_out.sum() or lo_out.sum():
            line = (f"**{int(hi_out.sum() + lo_out.sum())} outlier titles** fall outside the 1.5×IQR fences "
                    f"({int(hi_out.sum())} high, {int(lo_out.sum())} low).")
            if "Title" in df.columns and hi_out.sum():
                top = df.loc[s[hi_out].sort_values(ascending=False).index[:3], "Title"].astype(str)
                line += " Largest: " + ", ".join(top) + "."
            bullets.append(line)
        else:
            bullets.append("No titles fall outside the 1.5×IQR fences, so no single title dominates the average.")
    else:
        tab = describe_categorical(df[var], var)
        big, small = tab["Count"].idxmax(), tab["Count"].idxmin()
        bullets.append(f"**{big}** is the largest group ({tab.loc[big, 'Percent']:.1f}%) and **{small}** the "
                       f"smallest ({int(tab.loc[small, 'Count'])} titles, {tab.loc[small, 'Percent']:.1f}%).")
        bullets.append(f"Group sizes matter for the tests: estimates for {small} rest on the fewest titles, so its "
                       "confidence intervals are the widest" +
                       (" (fewer than 30 titles, so read it with care)." if tab["Count"].min() < 30 else "."))
    return "\n".join(f"- {b}" for b in bullets if b)


def moments_takeaways(df: pd.DataFrame, var: str, m: dict) -> str:
    """'Key Takeaways & What This Means' bullets for the Moments & Distribution tab."""
    sk, ku = m["skew"], m["kurt"]
    if abs(sk) < 0.5:
        skew_txt = (f"**Skewness {sk:.2f}:** tails are balanced, so typical and average titles look alike.")
    elif sk > 0:
        skew_txt = (f"**Skewness {sk:.2f}:** a long upper tail. A small number of titles sit far above the rest "
                    f"and drag the mean up, so the 'average title' overstates what a typical title achieves.")
    else:
        skew_txt = (f"**Skewness {sk:.2f}:** a long lower tail. A few weak titles pull the mean below the median.")
    if ku > 1:
        kurt_txt = (f"**Excess kurtosis {ku:.2f}:** extreme values are far more common than under a normal curve, "
                    "so a handful of titles can swing the mean and variance. Check results without them, or use "
                    "medians and a log scale.")
    elif ku < -1:
        kurt_txt = (f"**Excess kurtosis {ku:.2f}:** a flat distribution with few extremes; values are spread evenly "
                    "rather than clustered around one typical value.")
    else:
        kurt_txt = f"**Excess kurtosis {ku:.2f}:** tail weight is close to normal, so outliers are not a concern."
    bullets = [skew_txt, kurt_txt, VARIABLE_NOTES.get(var, "")]

    votes = [c for c in ("IMDb_Votes", "Log_Votes", "Votes_Per_Year") if c in df.columns]
    if var in votes and len(votes) > 1:
        sks = {c: float(stats.skew(pd.to_numeric(df[c], errors="coerce").dropna())) for c in votes}
        line = "**Popularity measures compared (skewness):** " + ", ".join(f"{c} {v:.2f}" for c, v in sks.items())
        if "IMDb_Votes" in sks and "Log_Votes" in sks:
            line += (f". Taking logs cuts skewness from {sks['IMDb_Votes']:.2f} to {sks['Log_Votes']:.2f}, which is "
                     "why Log_Votes is the better variable for comparing popularity across groups.")
        bullets.append(line)
    bullets.append("**For testing:** " + (
        "the shape is close enough to normal that t-tests and ANOVA on the mean are straightforward."
        if abs(sk) < 1 and ku <= 3 else
        "with n ≥ 30 per group the CLT still supports mean-based tests, but the result will reflect the outliers; "
        "a log-scale version (Log_Votes) or a median-based comparison is the robust alternative."))
    return "\n".join(f"- {b}" for b in bullets if b)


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
         "p": float(res.pvalue), "ci": (float(ci.low), float(ci.high)), "group": group, "value": value,
         "d": cohens_d(a, b)}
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
        f"Effect size: Cohen's d = {r['d']:.4f}\n"
        f"Decision (alpha = {ALPHA}): {r['decision']}"
    )
    return r


def cohens_d(a: np.ndarray, b: np.ndarray) -> float:
    """Standardised mean difference with pooled SD."""
    na, nb = a.size, b.size
    pooled = np.sqrt(((na - 1) * a.var(ddof=1) + (nb - 1) * b.var(ddof=1)) / (na + nb - 2))
    return float((a.mean() - b.mean()) / pooled) if pooled > 0 else float("nan")


def _magnitude_d(d: float) -> str:
    d = abs(d)
    return "negligible" if d < 0.2 else "small" if d < 0.5 else "medium" if d < 0.8 else "large"


def _fmt_val(x: float, value: str) -> str:
    return f"{x:,.0f}" if value in ("IMDb_Votes", "Votes_Per_Year") else f"{x:,.2f}"


def interpret_t_test(r: dict, df: pd.DataFrame | None = None) -> dict:
    """'What This Data Means' + 'Actionable Business Proposition' for a Welch t-test result."""
    g1, g2 = r["levels"]
    m1, m2 = r["means"]
    value, group = r["value"], r["group"]
    var = LABELS.get(value, value)
    hi, lo = (g1, g2) if m1 > m2 else (g2, g1)
    gap = abs(m1 - m2)
    mag = _magnitude_d(r["d"])
    ci = f"[{_fmt_val(r['ci'][0], value)}, {_fmt_val(r['ci'][1], value)}]"
    scale = f" On IMDb's 10-point scale that is {gap:.2f} points." if value == "IMDb_Score" else ""
    if r["p"] < ALPHA:
        means = (f"**{r['decision']}** ({_p_vs_alpha(r['p'])}). The average {var} is **{_fmt_val(m1, value)}** "
                 f"for {g1} titles versus **{_fmt_val(m2, value)}** for {g2} titles: {hi} is higher by "
                 f"{_fmt_val(gap, value)}. The 95% CI for the difference {ci} excludes 0, so the gap is unlikely "
                 f"to be sampling noise.{scale} Practical magnitude: Cohen's d = {r['d']:.2f} (**{mag}** effect).")
    else:
        means = (f"**{r['decision']}** ({_p_vs_alpha(r['p'])}). The average {var} is {_fmt_val(m1, value)} "
                 f"for {g1} titles and {_fmt_val(m2, value)} for {g2} titles. A gap of {_fmt_val(gap, value)} "
                 f"is within what random sampling alone would produce: the 95% CI {ci} contains 0.{scale} "
                 f"Practical magnitude: Cohen's d = {r['d']:.2f} ({mag} effect).")
    prop = _two_group_proposition(r["p"] < ALPHA, value, group, hi, lo, mag, df)
    return {"bottom": plain_answer("t", r), "means": means, "proposition": prop,
            "learn_more": _skew_note(value).strip()}


def _skew_note(value: str) -> str:
    if value in ("IMDb_Votes", "Votes_Per_Year"):
        return (f"\n\n*Note:* {value} is strongly right-skewed, so group means are pulled up by a few viral titles. "
                "Re-run the test on **Log_Votes** for a result that reflects the typical title.")
    return ""


# ------------------------------------------------- business propositions (shared)

QUALITY_COL, DEMAND_COL = "IMDb_Score", "Votes_Per_Year"
DEMAND_COLS = ("IMDb_Votes", "Log_Votes", "Votes_Per_Year")
PROFILE_COLS = {"quality": "Mean IMDb_Score", "demand": "Median Votes_Per_Year"}

GROUP_LEVER = {
    "Origin": "licensing and production budget between US and International titles",
    "Format": "capital between Movies and TV Shows",
    "Release_Era": "spend between library titles (pre-2018) and recent releases (2018+)",
    "Target_Age_Tier": "demographic targeting budget across the Family, Teen and Mature tiers",
}


def quality_demand_profile(df: pd.DataFrame, group: str) -> pd.DataFrame:
    """Per group level: n, mean IMDb_Score (quality) and median Votes_Per_Year (age-adjusted demand)."""
    sub = df.dropna(subset=[group])
    keys = sub[group].astype(str)
    g = sub.groupby(keys)
    out = pd.DataFrame({"n": g.size()})
    if QUALITY_COL in sub.columns:
        out[PROFILE_COLS["quality"]] = g[QUALITY_COL].mean()
    if DEMAND_COL in sub.columns:
        out[PROFILE_COLS["demand"]] = g[DEMAND_COL].median()
    return out.reindex(ordered_levels(keys, group))


def _other_dimension(value: str) -> tuple[str, str] | None:
    """(profile column, plain label) for the KPI the tested variable does NOT measure."""
    if value == QUALITY_COL:
        return PROFILE_COLS["demand"], "age-adjusted demand (median votes per year)"
    if value in DEMAND_COLS:
        return PROFILE_COLS["quality"], "quality (mean IMDb score)"
    return None


def _fmt_profile(col: str, x: float) -> str:
    return f"{x:,.2f}" if col == PROFILE_COLS["quality"] else f"{x:,.0f} votes/yr"


def _objective(value: str) -> str:
    return "quality, critical reputation and retention" if value == QUALITY_COL else "reach and audience volume"


def _two_group_proposition(significant: bool, value: str, group: str, hi: str, lo: str, mag: str,
                           df: pd.DataFrame | None) -> str:
    var = LABELS.get(value, value)
    lever = GROUP_LEVER.get(group, f"budget across {group} groups")
    if value == "Duration":
        if significant:
            return (f"**Plan production cost and scheduling around the length gap, not quality.** {hi} titles run "
                    f"longer on average, which raises per-title production cost and the viewing-time commitment. "
                    f"Duration is a format/cost characteristic rather than a success metric, so it should not move "
                    f"{lever} by itself; test IMDb_Score or Votes_Per_Year before reallocating.")
        return ("**No length-based adjustment needed.** Titles are similar in length across these groups, so "
                "production budgets per title and scheduling slots can be planned the same way for both.")

    other = _other_dimension(value)
    profile = quality_demand_profile(df, group) if df is not None and group in df.columns else None
    cross, agrees = "", None
    if other and profile is not None and other[0] in profile.columns and {hi, lo} <= set(profile.index):
        col, label = other
        x_hi, x_lo = profile.loc[hi, col], profile.loc[lo, col]
        agrees = bool(x_hi >= x_lo)
        cross = f"on {label}, {hi} scores {_fmt_profile(col, x_hi)} vs. {_fmt_profile(col, x_lo)} for {lo}"

    if significant:
        if agrees is None:
            rec = (f"**Shift incremental {lever} toward {hi}.** {hi} titles deliver a higher {var}; review what "
                   f"drives the gap for {lo} before cutting its spend.")
        elif agrees:
            rec = (f"**Shift incremental {lever} toward {hi}.** It also leads {cross}, so {hi} wins on both "
                   f"quality and demand, "
                   f"a double win that justifies tilting new acquisitions and commissions toward {hi}, while "
                   f"keeping {lo} at a maintenance level.")
        else:
            rec = (f"**Run a split strategy, not a wholesale shift.** {hi} leads on {var}, but {cross}, so "
                   f"{lo} wins on the other KPI. Fund {hi} for {_objective(value)}, keep {lo} for what it does better, "
                   f"and tie each budget line to the KPI it actually wins.")
        if mag in ("negligible", "small"):
            rec += (f" The effect is {mag}, so move budget at the margin (for example the next licensing cycle) "
                    "rather than restructuring the slate.")
        return rec
    rec = (f"**Do not reallocate {lever} on the basis of {var}.** {group} does not change the expected {var}, so "
           f"decide between {hi} and {lo} on cost per title, licensing terms and catalog gaps.")
    if cross:
        leader = hi if agrees else lo
        rec += (f" Descriptively, {cross}: {leader} leads there, so if that KPI is the goal, test "
                f"{'Votes_Per_Year / Log_Votes' if value == QUALITY_COL else 'IMDb_Score'} directly before acting.")
    return rec


def t_test_hypotheses(group: str, value: str, levels: list[str], subset: str = "All titles") -> dict:
    a, b = (levels + ["Group 1", "Group 2"])[:2] if len(levels) < 2 else levels[:2]
    var = LABELS.get(value, value)
    return {"h0_tex": rf"H_0:\ \mu_{{{_tex(a)}}} = \mu_{{{_tex(b)}}}",
            "ha_tex": rf"H_a:\ \mu_{{{_tex(a)}}} \neq \mu_{{{_tex(b)}}}",
            "h0": f"The mean {var} is the same for {a} and {b} titles.",
            "ha": f"The mean {var} differs between {a} and {b} titles (two-sided).",
            "note": f"μ = population mean of {value} · Welch two-sample t-test · α = {ALPHA} · {subset}"}


def anova_hypotheses(group: str, value: str, levels: list[str], subset: str = "All titles") -> dict:
    var = LABELS.get(value, value)
    eq = " = ".join(rf"\mu_{{{_tex(lv)}}}" for lv in levels)
    return {"h0_tex": rf"H_0:\ {eq}",
            "ha_tex": r"H_a:\ \text{at least one } \mu_j \text{ differs}",
            "h0": f"The mean {var} is the same in every {group} level ({', '.join(levels)}).",
            "ha": f"At least one {group} level has a different mean {var}.",
            "note": f"μ = population mean of {value} · one-way ANOVA F-test · α = {ALPHA} · {subset}"}


def chi_square_hypotheses(row: str, col: str) -> dict:
    return {"h0_tex": rf"H_0:\ \text{{{_tex_esc(row)}}} \perp \text{{{_tex_esc(col)}}}"
                      r"\quad (p_{ij} = p_{i\cdot}\, p_{\cdot j})",
            "ha_tex": rf"H_a:\ \text{{{_tex_esc(row)}}} \not\perp \text{{{_tex_esc(col)}}}"
                      r"\quad (p_{ij} \neq p_{i\cdot}\, p_{\cdot j} \text{ for some cell})",
            "h0": f"{row} and {col} are independent: the {col} mix is the same in every {row} category.",
            "ha": f"{row} and {col} are associated: the {col} mix differs across {row} categories.",
            "note": f"Pearson chi-square test of independence · α = {ALPHA} · valid when all E_ij ≥ 5"}


def _tex_esc(s: str) -> str:
    return str(s).replace("_", r"\_")


def _tex(level: str) -> str:
    return rf"\text{{{_tex_esc(level)}}}"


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
         "msb": msb, "msw": msw, "summary": summary, "eta2": ssb / (ssb + ssw) if ssb + ssw else 0.0,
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
        f"Effect size: eta-squared = {r['eta2']:.4f}\n"
        f"Decision (alpha = {ALPHA}): {r['decision']}"
    )
    return r


def _magnitude_eta(e: float) -> str:
    return "negligible" if e < 0.01 else "small" if e < 0.06 else "medium" if e < 0.14 else "large"


def interpret_anova(r: dict, tukey: dict | None = None, df: pd.DataFrame | None = None) -> dict:
    """'What This Data Means' + 'Actionable Business Proposition' for a one-way ANOVA (with Tukey if run)."""
    value, group = r["value"], r["group"]
    var = LABELS.get(value, value)
    s = r["summary"].sort_values("Mean", ascending=False)
    top, bottom = s.index[0], s.index[-1]
    k = len(r["levels"])
    m = k * (k - 1) // 2
    inflation = 1 - (1 - ALPHA) ** m
    mag = _magnitude_eta(r["eta2"])
    group_means = ", ".join(f"{lv} {_fmt_val(r['summary'].loc[lv, 'Mean'], value)} "
                            f"(n = {int(r['summary'].loc[lv, 'n'])})" for lv in r["levels"])
    size = (f"Practical magnitude: η² = {r['eta2']:.3f}, i.e. {group} explains {r['eta2']:.1%} of the "
            f"variation in {var} (**{mag}** effect).")
    why = (f"\n\n**Why ANOVA instead of multiple t-tests?** Comparing {k} groups pairwise needs {m} t-tests; "
           f"at α = {ALPHA} each, the family-wise chance of at least one false positive (Type I error) "
           f"inflates to 1 − (1 − {ALPHA})^{m} ≈ {inflation:.1%}. A single F-test keeps the overall "
           f"Type I error rate at {ALPHA:.0%}.")
    learn = (why + _skew_note(value)).strip()

    other = _other_dimension(value)
    profile = quality_demand_profile(df, group) if df is not None and group in df.columns else None
    cross, other_leader = "", None
    if other and profile is not None and other[0] in profile.columns and profile[other[0]].notna().any():
        col, label = other
        other_leader = str(profile[col].idxmax())
        cross = (f"On {label} the tiers rank " + ", ".join(
            f"{lv} {_fmt_profile(col, x)}" for lv, x in profile[col].sort_values(ascending=False).items()) + ". ")

    if r["p"] >= ALPHA:
        means = (f"**{r['decision']}** (F = {r['F']:.3f}, {_p_vs_alpha(r['p'])}). Group means: {group_means}. "
                 f"These differences are within what random sampling would produce. {size}")
        if value == "Duration":
            prop = ("**No length-based adjustment needed across tiers.** Titles are similar in length for every "
                    "audience, so per-title production budgets need not vary by tier.")
        else:
            prop = (f"**Do not re-weight {GROUP_LEVER.get(group, group)} on the basis of {var}.** Audience tier does "
                    f"not change the expected {var}, so balance the tiers on subscriber growth, retention and "
                    "licensing cost.")
            if cross:
                prop += (f" Descriptively: {cross}If that KPI is the goal, run this ANOVA on "
                         f"{'Votes_Per_Year / Log_Votes' if value == QUALITY_COL else 'IMDb_Score'} before acting.")
        return _anova_out(r, means, prop, learn)

    means = (f"**{r['decision']}** (F = {r['F']:.3f}, {_p_vs_alpha(r['p'])}). Mean {var} is not the same across "
             f"all {group} levels: {group_means}. {top} is highest and {bottom} lowest. {size}")
    best = [top]
    if tukey is not None:
        t = tukey["table"]
        sig, nonsig = t[t["Significant"]], t[~t["Significant"]]
        means += ("\n\n**Tukey HSD post-hoc:** significant pairs: "
                  + (", ".join(f"{c} ({d:+,.2f})" for c, d in zip(sig["Comparison"], sig["diff"])) or "none")
                  + "; not significant: " + (", ".join(nonsig["Comparison"]) or "none") + ".")
        top_pairs = t[(t["a"] == top) | (t["b"] == top)]
        tied = top_pairs[~top_pairs["Significant"]]
        best += sorted({lv for lv in list(tied["a"]) + list(tied["b"]) if lv != top})

    if value == "Duration":
        prop = (f"**Budget production cost by tier, not quality.** {top} titles run longest on average, which raises "
                "per-title cost and the viewer's time commitment. Duration is a cost/format characteristic, so use "
                "it for scheduling and budgeting rather than to pick which audience to target.")
        return _anova_out(r, means, prop, learn)
    if len(best) == 1:
        prop = (f"**Prioritise {top}-targeted content when {var} is the goal.** {top} titles beat every other tier "
                f"significantly on {var}.")
    else:
        prop = (f"**Treat {' and '.join(best)} as equally strong on {var}.** {top} has the highest mean but is not "
                f"significantly different from {', '.join(best[1:])}, so choose between them on cost and reach.")
    if bottom not in best:
        prop += f" Review the {bottom} budget, which trails {top} significantly."
    if cross:
        if other_leader in best:
            prop += (f" {cross}{other_leader} also leads on that KPI, making it the strongest all-round tier for "
                     "marketing and commissioning spend.")
        else:
            prop += (f" {cross}{other_leader} leads on that KPI instead, so allocate by objective: "
                     f"{' / '.join(best)} for {_objective(value)}, {other_leader} for the other KPI.")
    if mag in ("negligible", "small"):
        prop += f" Because the effect is {mag}, adjust the tier mix gradually rather than restructuring the slate."
    return _anova_out(r, means, prop, learn)


def _anova_out(r: dict, means: str, prop: str, learn: str) -> dict:
    return {"bottom": plain_answer("anova", r), "means": means, "proposition": prop, "learn_more": learn}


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


def interpret_chi_square(r: dict, df: pd.DataFrame | None = None) -> dict:
    """'What This Data Means' + 'Actionable Business Proposition' for a chi-square test of independence."""
    row, col = r["row"], r["col"]
    prop_tab = r["row_prop"]
    obs = r["observed"]
    caveat = ("" if r["valid"] else
              f"\n\n⚠️ At least one expected count is below 5 (min = {r['min_expected']:.2f}), so the "
              "chi-square approximation may be unreliable; consider merging sparse categories or "
              "Fisher's exact test.")
    strength = ("negligible" if r["cramers_v"] < 0.1 else "weak" if r["cramers_v"] < 0.3
                else "moderate" if r["cramers_v"] < 0.5 else "strong")
    mix = "\n".join(f"- **{ri}** (n = {int(obs.loc[ri].sum())}): "
                    + ", ".join(f"{cj} {prop_tab.loc[ri, cj]:.0%}" for cj in prop_tab.columns)
                    for ri in prop_tab.index)
    stat = f"X² = {r['chi2']:.3f}, df = {r['df']}, {_p_vs_alpha(r['p'])}"

    if r["p"] >= ALPHA:
        means = (f"**{r['decision']}** ({stat}). There is no evidence of an association between {row} and {col}: "
                 f"the {col} mix is statistically the same across {row} categories (Cramér's V = "
                 f"{r['cramers_v']:.3f}).\n\n{col} mix within each {row}:\n{mix}{caveat}")
        prop = (f"**Plan {row} and {col} decisions independently.** The catalog is already balanced on these two "
                f"dimensions, so a decision on {row} (e.g. what to license) does not lock in a particular {col} "
                "profile. Keep the current mix and use quality and demand KPIs to decide where to add titles.")
        return {"bottom": plain_answer("chi", r), "means": means, "proposition": prop, "learn_more": ""}

    resid = (obs - r["expected"]) / np.sqrt(r["expected"])
    i, j = np.unravel_index(np.nanargmax(resid.to_numpy()), resid.shape)
    u, v = np.unravel_index(np.nanargmin(resid.to_numpy()), resid.shape)
    ri, cj, ru, cu = resid.index[i], resid.columns[j], resid.index[u], resid.columns[v]
    means = (f"**{r['decision']}** ({stat}). {row} and {col} are associated ({strength} association, "
             f"Cramér's V = {r['cramers_v']:.3f}). The {col} mix differs by {row}:\n{mix}\n\n"
             f"Most over-represented: **{ri} × {cj}** ({int(obs.loc[ri, cj])} titles vs. "
             f"{r['expected'].loc[ri, cj]:.1f} expected under independence). Most under-represented: "
             f"**{ru} × {cu}** ({int(obs.loc[ru, cu])} vs. {r['expected'].loc[ru, cu]:.1f} expected).{caveat}")

    prop = (f"**Plan {row} and {col} jointly.** The catalog leans toward {ri} × {cj} content and is thin on "
            f"{ru} × {cu}.")
    perf = _cell_performance(df, row, col, ru, cu)
    if perf:
        n_cell, q_cell, q_all, d_cell, d_all = perf
        better = [name for name, c, a in (("quality", q_cell, q_all), ("demand", d_cell, d_all))
                  if c is not None and a is not None and c > a]
        detail = (f"Those {n_cell} {ru} × {cu} titles average IMDb {q_cell:.2f} (catalog {q_all:.2f}) and a median "
                  f"{d_cell:,.0f} votes/yr (catalog {d_all:,.0f}).")
        if better:
            prop += (f" {detail} They outperform the catalog on {' and '.join(better)}, so this gap is a "
                     f"**white-space opportunity**: commission or license more {ru} × {cu} titles.")
        else:
            prop += (f" {detail} They trail the catalog on both quality and demand, so the gap looks deliberate; "
                     f"keep concentrating spend where {ri} × {cj} already performs.")
        if n_cell < 10:
            prop += f" (Based on only {n_cell} titles, so treat this as a lead to investigate, not a final call.)"
    if strength in ("negligible", "weak"):
        prop += " The association is weak, so rebalance at the margin rather than overhauling the portfolio."
    return {"bottom": plain_answer("chi", r), "means": means, "proposition": prop, "learn_more": ""}


def _cell_performance(df, row, col, ri, cj):
    """(n, mean score, catalog mean score, median votes/yr, catalog median votes/yr) for one table cell."""
    if df is None or not {row, col, QUALITY_COL, DEMAND_COL} <= set(df.columns):
        return None
    cell = df[(df[row].astype(str) == ri) & (df[col].astype(str) == cj)]
    if cell.empty:
        return None
    return (len(cell), cell[QUALITY_COL].mean(), df[QUALITY_COL].mean(),
            cell[DEMAND_COL].median(), df[DEMAND_COL].median())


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
         "r2": r2, "adj_r2": adj_r2, "F": float(F), "p": pF,
         "X": X, "y": y, "fitted": X @ beta, "resid": resid}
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


def interpret_regression(r: dict) -> dict:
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
    learn = ("**Why this matters:** a t-test or ANOVA looks at one variable at a time, so a difference there "
            "can really be caused by another variable (e.g. Duration could differ by Age Tier only because "
            "Mature titles are more often TV shows). An effect that is significant in a single-variable test but not "
            "here was likely driven by the other variables. Because the titles are an observational sample, "
            "these are adjusted associations, not proof of cause and effect.")
    prop = (f"**Netflix takeaway:** base {var} decisions on the effects that remain significant here; treat the "
            "others as side effects of the catalog mix rather than levers to invest in.")
    return {"bottom": plain_answer("reg", r), "means": head + body, "proposition": prop, "learn_more": learn}


def regression_hypotheses(r: dict) -> dict:
    var = LABELS.get(r["outcome"], r["outcome"])
    return {"h0_tex": r"H_0:\ \beta_1 = \beta_2 = \dots = \beta_k = 0",
            "ha_tex": r"H_a:\ \text{at least one } \beta_j \neq 0",
            "h0": f"None of the selected characteristics is associated with a different expected {var}.",
            "ha": f"At least one selected characteristic is associated with a different expected {var}.",
            "note": f"β = effect of each dummy term vs. its reference level · overall F-test · α = {ALPHA}"}


# ------------------------------------------------------------ assumption checks

INDEPENDENCE_DETAIL = ("Each title appears once (duplicates removed) and titles are separate productions; this is "
                       "justified by the sampling design and cannot be tested from the data.")


def _check(name: str, status: str, detail: str) -> dict:
    return {"name": name, "status": status, "detail": detail}


def _independence() -> dict:
    return _check("Independence", "info", INDEPENDENCE_DETAIL)


def _shapiro(x: np.ndarray) -> float:
    """Shapiro-Wilk p-value; nan when there are fewer than 3 values or all values are equal."""
    x = np.asarray(x, float)
    if x.size < 3 or np.ptp(x) == 0:
        return float("nan")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return float(stats.shapiro(x).pvalue)


def _skew(x: np.ndarray) -> float:
    x = np.asarray(x, float)
    if x.size < 3 or np.ptp(x) == 0:
        return 0.0
    return float(stats.skew(x))


def _levene(data: list[np.ndarray]) -> float:
    with warnings.catch_warnings(), np.errstate(all="ignore"):
        warnings.simplefilter("ignore")
        return float(stats.levene(*data).pvalue)


def normality_check(pvals: list[float], ns: list[int], skews: list[float], label: str,
                    names: list[str] | None = None, clt_ns: list[int] | None = None) -> dict:
    """Normality verdict that weighs sample size (CLT) and skew, not the Shapiro p-value alone.

    `clt_ns` (default `ns`) are the sample sizes the Central Limit Theorem rule is judged on, e.g. the smallest
    group size when Shapiro-Wilk runs on pooled ANOVA residuals."""
    clt_ns = ns if clt_ns is None else clt_ns
    name = f"Normality ({label})"
    if any(n < 3 for n in ns):
        return _check(name, "info", "Not tested: too few values to test (n < 3) in at least one group.")
    if any(np.isnan(p) for p in pvals):
        return _check(name, "info", "Not tested: values are constant in at least one group, so the test is "
                                    "not applicable.")
    names = names or [f"group {i + 1}" for i in range(len(pvals))]
    numbers = "; ".join(f"{nm}: n = {n}, Shapiro p {_p4(p)}, skew = {sk:.2f}"
                        for nm, n, p, sk in zip(names, ns, pvals, skews))
    if any(abs(sk) >= 2 for sk in skews):
        return _check(name, "warn", f"{numbers}. The distribution is very skewed (|skew| ≥ 2), so the Central "
                                    "Limit Theorem works slowly and the mean is driven by a few extreme titles. "
                                    "A log-scale variable (e.g. Log_Votes) or a Movies/TV subset is more reliable.")
    if all(p >= ALPHA for p in pvals):
        return _check(name, "ok", f"{numbers}. No evidence against normality.")
    if any(p < ALPHA and n < 30 for p, n in zip(pvals, clt_ns)):
        return _check(name, "warn", f"{numbers}. Normality is rejected in a group with fewer than 30 titles, "
                                    "so the test result should be read with caution.")
    return _check(name, "ok", f"{numbers}. Normality is not perfect, but with at least 30 titles behind each estimate "
                              "the Central Limit Theorem makes the test on means reliable.")


def _p4(p: float) -> str:
    return f"= {p:.4f}" if p >= 1e-4 else "< 0.0001"


def _outliers(levels: list[str], data: list[np.ndarray]) -> dict:
    parts = []
    for lv, d in zip(levels, data):
        q1, q3 = np.percentile(d, [25, 75])
        k = int(((d < q1 - 1.5 * (q3 - q1)) | (d > q3 + 1.5 * (q3 - q1))).sum())
        parts.append(f"{lv}: {k} of {d.size}")
    return _check("Outliers", "info", "Titles outside the 1.5×IQR fences: " + "; ".join(parts) + ".")


def t_test_assumptions(df: pd.DataFrame, group: str, value: str) -> dict:
    levels, data = _groups(df, group, value)
    norm = normality_check([_shapiro(d) for d in data], [d.size for d in data], [_skew(d) for d in data],
                           "per group", levels)
    p = _levene(data) if all(d.size >= 2 for d in data) else float("nan")
    if np.isnan(p):
        lev = _check("Equal variances", "info", "Levene's test could not be computed for these groups. Welch's "
                                                "t-test does not require equal variances.")
    else:
        lev = _check("Equal variances", "ok", f"Levene p = {p:.4f}. Welch's t-test does not require equal "
                                              "variances, so the result is valid either way.")
    return {"checks": [_independence(), norm, lev, _outliers(levels, data)], "qq": dict(zip(levels, data))}


def welch_anova(df: pd.DataFrame, group: str, value: str) -> dict:
    """Welch's one-way ANOVA (robust to unequal variances)."""
    _, data = _groups(df, group, value, min_n=2)
    if any(d.var(ddof=1) == 0 for d in data):
        raise ValueError("Welch's ANOVA is not defined when a group has no variation.")
    k = len(data)
    n = np.array([d.size for d in data], float)
    m = np.array([d.mean() for d in data])
    w = n / np.array([d.var(ddof=1) for d in data])
    mw = (w * m).sum() / w.sum()
    lam = (((1 - w / w.sum()) ** 2) / (n - 1)).sum()
    F = ((w * (m - mw) ** 2).sum() / (k - 1)) / (1 + 2 * (k - 2) * lam / (k ** 2 - 1))
    df1, df2 = k - 1, (k ** 2 - 1) / (3 * lam)
    return {"F": float(F), "df1": float(df1), "df2": float(df2), "p": float(stats.f.sf(F, df1, df2))}


def anova_assumptions(df: pd.DataFrame, group: str, value: str) -> dict:
    levels, data = _groups(df, group, value, min_n=2)
    resid = np.concatenate([d - d.mean() for d in data])
    small = int(np.argmin([d.size for d in data]))
    norm = normality_check([_shapiro(resid)], [resid.size], [_skew(resid)], "residuals",
                           ["Shapiro on pooled residuals"], clt_ns=[data[small].size])
    sds = [d.std(ddof=1) for d in data]
    p = _levene(data)
    welch = None
    if min(sds) == 0:
        lev = _check("Equal variances", "info", "Values are constant in at least one group, so Levene's test and "
                                                "Welch's ANOVA are not applicable.")
    elif np.isnan(p):
        lev = _check("Equal variances", "info", "Levene's test could not be computed for these groups.")
    elif p >= ALPHA:
        lev = _check("Equal variances", "ok", f"Levene p = {p:.4f} ≥ {ALPHA}: no evidence that the group "
                                              "variances differ, so the standard F-test applies.")
    else:
        welch = welch_anova(df, group, value)
        lev = _check("Equal variances", "warn", f"Levene p = {p:.4f} < {ALPHA}: the group variances differ, so "
                                                "Welch's ANOVA is shown as a robustness check.")
    ratio_txt = (f"Largest/smallest SD ratio = {max(sds) / min(sds):.2f} (a common rule of thumb is below 2)."
                 if min(sds) > 0 else "SD ratio not defined: at least one group has no variation.")
    sizes = _check("Group sizes", "info", f"Smallest group: {levels[small]} (n = {data[small].size}). {ratio_txt}")
    return {"checks": [_independence(), norm, lev, sizes], "qq": {"Residuals": resid}, "welch": welch}


def chi_square_assumptions(r: dict) -> dict:
    exp = _check("Expected counts ≥ 5", "ok" if r["valid"] else "warn",
                 f"Smallest expected count E_ij = {r['min_expected']:.2f}. "
                 + ("Every cell meets the E_ij ≥ 5 rule, so the chi-square approximation is reliable."
                    if r["valid"] else
                    "At least one cell is below 5, so the chi-square approximation may be unreliable."))
    cat = _check("Categorical data", "info", f"Both {r['row']} and {r['col']} are categorical, and the table "
                                             "contains counts of titles.")
    return {"checks": [exp, _independence(), cat]}


def _r_squared(X: np.ndarray, y: np.ndarray) -> float:
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    sst = float(((y - y.mean()) ** 2).sum())
    return 1 - float(((y - X @ beta) ** 2).sum()) / sst if sst > 0 else 1.0


def generalized_vif(r: dict) -> pd.Series:
    """Adjusted generalised VIF, GVIF^(1/(2·df)), per predictor (Fox & Monette, 1992).

    GVIF = det(R11)·det(R22)/det(R), where R is the correlation matrix of all dummy columns and R11 / R22 the
    blocks for this predictor's dummies and for all other dummies. A single predictor always gives 1.0."""
    X = r["X"][:, 1:]
    owner = np.array(r["coef"]["predictor"].iloc[1:])
    preds = list(dict.fromkeys(owner))
    if len(preds) == 1:
        return pd.Series(1.0, index=preds)
    R = np.corrcoef(X, rowvar=False)
    det_all = np.linalg.det(R)
    out = {}
    for pr in preds:
        a = owner == pr
        gvif = np.linalg.det(R[np.ix_(a, a)]) * np.linalg.det(R[np.ix_(~a, ~a)]) / det_all
        out[pr] = float(gvif ** (1 / (2 * a.sum())))
    return pd.Series(out)


def regression_assumptions(r: dict) -> dict:
    X, resid, fitted = r["X"], r["resid"], r["fitted"]
    n, k = X.shape
    norm = normality_check([_shapiro(resid)], [n], [_skew(resid)], "residuals", ["Residuals"])

    lm = n * _r_squared(X, resid ** 2)
    p_bp = float(stats.chi2.sf(lm, k - 1))
    bp = (_check("Constant variance", "ok", f"Breusch-Pagan p = {p_bp:.4f} ≥ {ALPHA}: no evidence that the "
                                            "spread of the errors changes across titles.")
          if p_bp >= ALPHA else
          _check("Constant variance", "warn", f"Breusch-Pagan p = {p_bp:.4f} < {ALPHA}: the spread of the errors "
                                              "changes across titles; standard errors may be off; treat "
                                              "borderline p-values with caution."))

    vif = generalized_vif(r)
    vif_txt = ", ".join(f"{nm} {v:.2f}" for nm, v in vif.items())
    limit = np.sqrt(5)
    mc = (_check("Multicollinearity", "ok", f"Adjusted GVIF (GVIF^(1/(2·df)), one value per predictor): {vif_txt}. "
                                            f"All below √5 ≈ {limit:.2f} (the equivalent of VIF < 5), so the "
                                            "predictors do not overlap enough to distort the estimates.")
          if (vif < limit).all() else
          _check("Multicollinearity", "warn", f"Adjusted GVIF (GVIF^(1/(2·df)), one value per predictor): "
                                              f"{vif_txt}. At least one is {limit:.2f} or more (VIF ≥ 5), so "
                                              "overlapping predictors may make individual estimates unstable."))
    lin = _check("Linearity", "info", "All predictors are categorical dummies, so a straight-line (linearity) "
                                      "assumption does not apply.")
    return {"checks": [_independence(), norm, bp, mc, lin], "qq": {"Residuals": resid},
            "fitted": fitted, "resid": resid, "vif": vif}


GLOSSARY = {
    "H0 / Ha": "The null hypothesis H0 says there is no difference or association; the alternative Ha says there is.",
    "α (significance level)": "The false-alarm risk we accept, here 5%: we reject H0 only when p is below 0.05.",
    "p-value": "How surprising the data would be if H0 were true; a small p-value is evidence against H0.",
    "Confidence interval": "A range of plausible values for the true difference; if a 95% interval excludes 0, "
                           "the difference is significant at α = 0.05.",
    "Effect size (Cohen's d, η², Cramér's V)": "How large a difference or association is in practical terms, "
                                               "separate from whether it is statistically significant.",
    "Welch's t-test": "A two-group comparison of means that does not assume the two groups have equal variances.",
    "Tukey HSD": "A follow-up to ANOVA that compares every pair of groups while keeping the overall error rate at 5%.",
    "Central Limit Theorem": "With about 30 or more observations per group, sample means are roughly normal even "
                             "when the data are not, so tests on means stay reliable.",
    "Skewness": "Asymmetry of a distribution; positive values mean a long upper tail of unusually high values.",
    "Kurtosis": "Tail weight of a distribution; positive excess kurtosis means more extreme values than a normal curve.",
}


# ------------------------------------------------------------ research questions

RQ_THEMES = {
    "Quality": "Where should production and licensing money go for better-rated content?",
    "Audience demand": "Which titles attract more viewers' attention?",
    "Portfolio mix": "Is the catalog balanced, and is it shifting?",
    "Drivers together": "What still matters when everything is considered at once?",
}

RQ_METHOD_NOTE = (
    "Questions were chosen for business relevance before looking at results; some answers are 'no difference', "
    "which is itself useful. Testing 13 questions raises the chance that at least one result is a false positive, "
    "so the table also shows which results survive a Holm correction."
)

_TABS = {"t": "Two-Sample t-Test", "anova": "One-Way ANOVA", "chi": "Chi-Square Test", "reg": "Multiple Regression"}
_TESTS = {"t": "Welch two-sample t-test", "anova": "One-way ANOVA + Tukey HSD",
          "chi": "Pearson chi-square test", "reg": "Multiple regression (OLS)"}
_ALL = list(REGRESSION_PREDICTORS)


def _rq(id_, theme, question, why, kind, params, hypotheses):
    return {"id": id_, "theme": theme, "question": question, "why": why, "kind": kind, "tab": _TABS[kind],
            "params": params, "hypotheses": hypotheses}


RESEARCH_QUESTIONS = [
    _rq("RQ1", "Quality", "Do TV Shows and Movies differ in average IMDb score?",
        "Decides how to split production capital between films and series.",
        "t", {"group": "Format", "value": "IMDb_Score"}, "H0: μ(Movie) = μ(TV Show)  vs.  Ha: they differ"),
    _rq("RQ2", "Quality", "Do US and International titles differ in average IMDb score?",
        "Tests whether US licensing buys better-rated content than international deals.",
        "t", {"group": "Origin", "value": "IMDb_Score"}, "H0: μ(US) = μ(International)  vs.  Ha: they differ"),
    _rq("RQ3", "Quality", "Are recent titles (2018+) rated differently from library titles (pre-2018)?",
        "Weighs new releases against licensing the back-catalog.",
        "t", {"group": "Release_Era", "value": "IMDb_Score"},
        "H0: μ(Legacy_Pre_2018) = μ(Modern_2018_Plus)  vs.  Ha: they differ"),
    _rq("RQ4", "Quality", "Does average IMDb score differ across the Family, Teen and Mature tiers?",
        "Shows whether any audience tier is a quality leader worth prioritising.",
        "anova", {"group": "Target_Age_Tier", "value": "IMDb_Score"},
        "H0: μ(Family) = μ(Teen) = μ(Mature)  vs.  Ha: at least one differs"),
    _rq("RQ5", "Audience demand", "Do US titles attract a larger audience (Log_Votes) than International titles?",
        "Tests whether US titles still draw bigger audiences than international ones.",
        "t", {"group": "Origin", "value": "Log_Votes"}, "H0: μ(US) = μ(International)  vs.  Ha: they differ"),
    _rq("RQ6", "Audience demand", "Do Movies and TV Shows differ in audience size (Log_Votes)?",
        "Compares the audience pull of films and series.",
        "t", {"group": "Format", "value": "Log_Votes"}, "H0: μ(Movie) = μ(TV Show)  vs.  Ha: they differ"),
    _rq("RQ7", "Audience demand", "Does audience size (Log_Votes) differ across age tiers?",
        "Shows which audience tier attracts the most attention.",
        "anova", {"group": "Target_Age_Tier", "value": "Log_Votes"},
        "H0: μ(Family) = μ(Teen) = μ(Mature)  vs.  Ha: at least one differs"),
    _rq("RQ8", "Audience demand", "Do recent titles draw more votes per year than library titles?",
        "Checks whether new titles earn more yearly engagement than older ones (age-adjusted).",
        "t", {"group": "Release_Era", "value": "Votes_Per_Year"},
        "H0: μ(Legacy_Pre_2018) = μ(Modern_2018_Plus)  vs.  Ha: they differ"),
    _rq("RQ9", "Portfolio mix", "Has the catalog shifted toward International content in recent years?",
        "Reveals whether the catalog has shifted toward international content.",
        "chi", {"row": "Release_Era", "col": "Origin"},
        "H0: Release_Era and Origin are independent  vs.  Ha: associated"),
    _rq("RQ10", "Portfolio mix", "Is a title's origin related to the audience tier it targets?",
        "Shows whether US and international titles serve different audiences.",
        "chi", {"row": "Origin", "col": "Target_Age_Tier"},
        "H0: Origin and Target_Age_Tier are independent  vs.  Ha: associated"),
    _rq("RQ11", "Portfolio mix", "Is Format related to the audience tier?",
        "Shows whether films and series target different audiences.",
        "chi", {"row": "Format", "col": "Target_Age_Tier"},
        "H0: Format and Target_Age_Tier are independent  vs.  Ha: associated"),
    _rq("RQ12", "Drivers together", "Which characteristics drive IMDb score once the others are held constant?",
        "Separates real quality drivers from side effects of the catalog mix.",
        "reg", {"outcome": "IMDb_Score", "predictors": _ALL}, "H0: all β = 0  vs.  Ha: at least one β ≠ 0"),
    _rq("RQ13", "Drivers together",
        "Which characteristics drive audience size (Log_Votes) once the others are held constant?",
        "Separates real demand drivers from side effects of the catalog mix.",
        "reg", {"outcome": "Log_Votes", "predictors": _ALL}, "H0: all β = 0  vs.  Ha: at least one β ≠ 0"),
]


def holm_adjust(pvals) -> np.ndarray:
    """Holm step-down adjusted p-values, returned in the original order."""
    p = np.asarray(pvals, float)
    m = p.size
    order = np.argsort(p)
    adj_sorted = np.minimum(1.0, np.maximum.accumulate((m - np.arange(m)) * p[order]))
    out = np.empty(m)
    out[order] = adj_sorted
    return out


def plain_answer(kind: str, r: dict) -> str:
    """One-sentence answer starting with 'Yes:' (significant at α) or 'No:'."""
    sig = r["p"] < ALPHA
    if kind == "t":
        (g1, g2), (m1, m2), v = r["levels"], r["means"], r["value"]
        if not sig:
            return f"No: {v} is similar for {g1} ({_fmt_val(m1, v)}) and {g2} ({_fmt_val(m2, v)})."
        (hi, mh), (lo, ml) = sorted([(g1, m1), (g2, m2)], key=lambda t: -t[1])
        return f"Yes: {hi} titles average {_fmt_val(mh, v)} vs. {_fmt_val(ml, v)} for {lo} ({v})."
    if kind == "anova":
        v, s = r["value"], r["summary"]["Mean"]
        if not sig:
            return f"No: {v} is similar across {', '.join(r['levels'])}."
        top, bottom = s.idxmax(), s.idxmin()
        return (f"Yes: {v} differs by {r['group']}; {top} highest ({_fmt_val(s[top], v)}), "
                f"{bottom} lowest ({_fmt_val(s[bottom], v)}).")
    if kind == "chi":
        if not sig:
            return f"No: the {r['col']} mix is similar across {r['row']} categories."
        return f"Yes: the {r['col']} mix differs by {r['row']} (Cramér's V = {r['cramers_v']:.2f})."
    if kind == "reg":
        if not sig:
            return f"No: no evidence that these characteristics explain {r['outcome']}."
        terms = r["coef"].drop(index="(Intercept)")
        sig = terms[terms["Pr(>|t|)"] < ALPHA]
        names = ", ".join(f"{pr} ({lv})" for pr, lv in zip(sig["predictor"], sig["level"])) or "none individually"
        return f"Yes: together they explain {r['r2']:.0%} of {r['outcome']}; significant: {names}."
    raise ValueError(f"Unknown test kind '{kind}'.")


def match_research_question(kind: str, params: dict, subset: str = "All titles") -> dict | None:
    """The research question answered by these selections (only on the full sample), else None."""
    if subset != "All titles":
        return None
    for q in RESEARCH_QUESTIONS:
        if q["kind"] != kind:
            continue
        want = q["params"]
        if kind == "reg":
            if params.get("outcome") == want["outcome"] and set(params.get("predictors", [])) == set(want["predictors"]):
                return q
        elif all(params.get(k) == v for k, v in want.items()):
            return q
    return None


def run_research_question(df: pd.DataFrame, q: dict) -> dict:
    """Run one research question's test on df; raises ValueError/KeyError if it cannot be run."""
    p = q["params"]
    if q["kind"] == "t":
        return welch_t_test(df, p["group"], p["value"])
    if q["kind"] == "anova":
        return one_way_anova(df, p["group"], p["value"])
    if q["kind"] == "chi":
        return chi_square(df, p["row"], p["col"])
    return ols_regression(df, p["outcome"], p["predictors"])


def _selections(q: dict) -> str:
    p = q["params"]
    if q["kind"] in ("t", "anova"):
        return f"Grouping: {p['group']} · Numeric: {p['value']}"
    if q["kind"] == "chi":
        return f"Row: {p['row']} · Column: {p['col']}"
    return f"Outcome: {p['outcome']} · Predictors: all four"


def _result_text(q: dict, r: dict, df: pd.DataFrame) -> str:
    kind = q["kind"]
    if kind == "anova" and r["p"] < ALPHA:
        t = tukey_hsd(df, q["params"]["group"], q["params"]["value"])["table"]
        pairs = ", ".join(t.loc[t["Significant"], "Comparison"]) or "none"
        return f"{r['decision']} ({_p_text(r['p'])}); Tukey: {pairs} differ"
    if kind == "chi":
        return f"{r['decision']} ({_p_text(r['p'])}, Cramér's V = {r['cramers_v']:.2f})"
    if kind == "reg":
        return f"{r['decision']} (overall F-test {_p_text(r['p'])}, R² = {r['r2']:.1%})"
    return f"{r['decision']} ({_p_text(r['p'])})"


def answer_research_questions(df: pd.DataFrame) -> pd.DataFrame:
    """Run every research question on the current data, with Holm-adjusted significance."""
    rows = []
    for q in RESEARCH_QUESTIONS:
        row = {"#": q["id"], "Theme": q["theme"], "Question": q["question"], "Why it matters": q["why"],
               "Test": _TESTS[q["kind"]], "Tab": q["tab"], "Selections": _selections(q), "p": np.nan,
               "Result (α = 0.05)": "Not testable with the current data", "Survives Holm?": "",
               "Answer": "Not testable with the current data"}
        try:
            r = run_research_question(df, q)
            row.update({"p": r["p"], "Result (α = 0.05)": _result_text(q, r, df),
                        "Answer": plain_answer(q["kind"], r)})
        except (ValueError, KeyError):
            pass
        rows.append(row)
    out = pd.DataFrame(rows)
    ok = out["p"].notna()
    if ok.any():
        adj = holm_adjust(out.loc[ok, "p"].to_numpy())
        out.loc[ok, "Survives Holm?"] = np.where(adj < ALPHA, "Yes", "No")
    return out
