# Project: Statistics of Business Term Project

## Objective
Build an English-language Python + Streamlit web application (`app.py`) modeled directly on an academic R Shiny statistics lab interface (clean top navigation tabs, left parameter-selection card, monospace statistical summary box, clean distribution/comparison chart below, and automated plain-English interpretation callout at the bottom).

## Code Layout
- `app.py` — Streamlit UI only (run with `streamlit run app.py`).
- `stats_core.py` — pure logic: data loading/cleaning (no synthetic fallback), statistics, R-style text blocks, interpretations. No Streamlit imports.
- `tests/test_stats_core.py` — run with `python -m pytest tests -q`.

## Data Ingestion & Cleaning (`data/STA TP.xlsx`)
- No file-upload UI and **no synthetic/demo fallback**. Data loads from the repository's `data/` folder: `pd.read_excel("data/STA TP.xlsx", sheet_name="Sayfa1")` (`DATA_FILE` / `DATA_SHEET` in `stats_core.py`). If the file is missing, `resolve_data()` raises a clear `FileNotFoundError` and the app shows it with `st.error` and stops.
- Excel schema (10 columns): `Title`, `Format`, `Target_Age_Tier`, `Origin`, `Release_Year`, `Duration`, `IMDb_Score`, `IMDb_Votes`, `Log_Votes` (log10 of votes), `Votes_per_ Year`.
- Cleaning rules on load (counts recorded in the report shown in the Overview cleaning log):
  1. Strip whitespace from string columns (`Title`, `Format`, `Target_Age_Tier`, `Origin`). Titles that Excel stored as times (e.g. `23:59`) are shown as typed.
  2. Rename `"Votes_per_ Year"` to `"Votes_Per_Year"`.
  3. Drop blank titles and duplicate titles (`df.drop_duplicates(subset=["Title"])`); show the final `n` prominently in Overview.
  4. Derive `Release_Era`: `"Legacy_Pre_2018"` if `Release_Year < 2018` else `"Modern_2018_Plus"`.
  5. Parse numeric columns defensively (comma decimals, thousands separators) and count unreadable values.
- `"10 000 timmar"` is a real title in this dataset and is **not** dropped.

## Variables
- **Numeric (6):** `IMDb_Score`, `IMDb_Votes`, `Log_Votes`, `Votes_Per_Year`, `Duration`, `Release_Year`.
- **Categorical (4):** `Format` (`Movie`, `TV Show`), `Target_Age_Tier` (`Family`, `Teen`, `Mature`), `Origin` (`US`, `International`), `Release_Era` (`Legacy_Pre_2018`, `Modern_2018_Plus`).
- Test value choices (t-test, ANOVA, regression outcome): `IMDb_Score` (default), `Votes_Per_Year`, `Log_Votes`, `IMDb_Votes`, `Duration`.

## Standard Test-Page Layout (`Two-Sample t-Test`, `One-Way ANOVA`, `Chi-Square Test`)
1. **Top — Formal Hypotheses** (bordered container, full width, above the parameter card): $H_0$ and $H_a$ rendered with `st.latex` for the current selections (e.g. $H_0: \mu_{\text{US}} = \mu_{\text{International}}$), a plain-English line for each, and $\alpha = 0.05$. Built by `t_test_hypotheses` / `anova_hypotheses` / `chi_square_hypotheses`.
2. **Middle** — left parameter card + monospace output (`st.code`) and Plotly chart (plus Tukey HSD / observed vs. expected tables as specified below).
3. **Bottom — "Business Proposition & What This Data Means"** (`st.container(border=True)`), from `interpret_t_test` / `interpret_anova` / `interpret_chi_square`, each returning `{"means", "proposition"}`:
   - **What This Data Means:** decision at α = 0.05, group means/proportions, practical magnitude (Cohen's d, η², Cramér's V).
   - **Actionable Business Proposition for Netflix:** adapts to Reject vs. Fail to Reject, and cross-checks quality (mean `IMDb_Score`) against age-adjusted demand (median `Votes_Per_Year`) via `quality_demand_profile` before recommending a budget/licensing/targeting shift.
- `Variable Types` and `Moments & Distribution` end with a **"Key Takeaways & What This Means"** box (`variable_takeaways` / `moments_takeaways`), including why `Log_Votes` compresses the viral outliers of `IMDb_Votes`.

## Visual & Layout Style (Match Reference Screenshots)
- Clean light academic theme (`st.set_page_config(layout="wide")`), crisp bordered summary containers (`st.container(border=True)`), monospace statistical output blocks (`st.code(..., language="text")`) formatted cleanly like R statistical summaries, and high-clarity Plotly charts.
- Top horizontal navigation using `st.tabs` with these exact 7 English tabs:
  1. `Overview`
  2. `Variable Types`
  3. `Moments & Distribution`
  4. `Two-Sample t-Test`
  5. `One-Way ANOVA`
  6. `Chi-Square Test`
  7. `Multiple Regression`

## Exact Tab Specifications (Significance Level alpha = 0.05)

### Tab 1: Overview
- Header: **"Interactive Statistics Lab"**
- Bullet list showing the analytical workflow (`Variable Types` -> `Moments & Shape` -> `Two-Sample t-Test` -> `One-Way ANOVA` -> `Chi-Square Independence` -> `Multiple Regression` -> `Automated Interpretation`).
- Interactive searchable/filterable dataframe preview (`st.dataframe`) showing row count `n` and column summary.
- **Research Questions** card (`RESEARCH_QUESTIONS` / `answer_research_questions()` in `stats_core.py`): 4 business hypotheses (RQ1 Origin (US vs. International) -> IMDb_Score t-test; RQ2 Target_Age_Tier -> IMDb_Score ANOVA + Tukey; RQ3 Format x Target_Age_Tier chi-square; RQ4 Origin effect in the full regression), each with H0/Ha, test, tab name and a live decision on the current data ("Not testable with the current data" if a column is missing).
- **Data Quality & Sampling** card: cleaning log (source sheet, rows read, columns renamed, text cells trimmed, blank/duplicate titles removed, unreadable numeric values per column, Release_Era derivation, final `n`; from the report filled by `clean_data`/`load_data`), missing values per column, and the `SAMPLING_NOTE` limitation (team-selected, non-random, observational sample).

### Tab 2: Variable Types
- Left column (`1/4` width, bordered card): Dropdown `Select Variable` (all 10 analysis variables).
- Right column (`3/4` width):
  - Bordered info box displaying `Type: Numeric Variable` (with `Mean`, `Median`, `Standard Deviation`, `IQR`) or `Type: Categorical Variable` (with category counts and percentages).
  - Histogram (for numeric) or Bar Chart (for categorical).
  - Footer note (`Why This Metric?` explaining why Mean/Variance apply to numeric variables and frequencies/proportions apply to categorical variables).

### Tab 3: Moments & Distribution
- Left column (`1/4` width, bordered card): Dropdown `Select Numeric Variable` (`IMDb_Score`, `IMDb_Votes`, `Log_Votes`, `Votes_Per_Year`, `Duration`, `Release_Year`).
- Right column (`3/4` width):
  - **4 equal-width bordered KPI cards** across the top:
    1. `1st Moment` — **Mean** (Center)
    2. `2nd Moment` — **Variance** (Spread, plus SD & IQR subtitle)
    3. `3rd Moment` — **Skewness** (Tail asymmetry via `scipy.stats.skew`)
    4. `4th Moment` — **Kurtosis** (Peak & tail heaviness via `scipy.stats.kurtosis(fisher=True)`)
  - Histogram below with **vertical dashed lines marking Mean (red) and Median (blue)** so center, peak, and skewness tails are visually clear.
  - **Automated Interpretation** box dynamically classifying the distribution (e.g., *"Distribution is right-skewed (Mean > Median) with heavy tails; sample size n >= 30 satisfies the Central Limit Theorem for mean comparisons."*).

### Tab 4: Two-Sample t-Test
- Left column (`1/4` width, bordered card):
  - `Grouping Variable (2 Levels)`: `Origin` (`US` vs. `International`), `Format` (`Movie` vs. `TV Show`), `Release_Era` (`Legacy_Pre_2018` vs. `Modern_2018_Plus`).
  - `Numeric Variable`: `IMDb_Score` (default), `Votes_Per_Year`, `Log_Votes`, `IMDb_Votes`, `Duration`.
  - `Content Subset` radio: `All titles` (default), `Movies only`, `TV Shows only` — filters on `Format` before the test (hidden when the grouping variable is `Format`). `Duration` is movie runtime vs. TV episode length, so whenever `Duration` is analysed on `All titles`, show a warning that the comparison is confounded by Format.
- Right column (`3/4` width):
  - Monospace statistical output block (`Welch Two-Sample t-Test`, formal $H_0$ and $H_a$, `t`, `df`, `p-value`, `95% Confidence Interval`, and group means).
  - Side-by-side Boxplot comparing the two groups.
  - Bottom **Business Proposition & What This Data Means** box (see Standard Test-Page Layout) stating the $\alpha = 0.05$ decision (`Reject H0` vs. `Fail to Reject H0`), Cohen's d, and a concrete Netflix content-budget proposition. Formal hypotheses box at the top.

### Tab 5: One-Way ANOVA
- Left column (`1/4` width, bordered card):
  - `Grouping Variable (3+ Levels)`: `Target_Age_Tier` (`Family`, `Teen`, `Mature`).
  - `Numeric Variable`: `IMDb_Score` (default), `Votes_Per_Year`, `Log_Votes`, `IMDb_Votes`, `Duration`.
  - `Content Subset` radio: `All titles` (default), `Movies only`, `TV Shows only` — filters on `Format` before the test. `Duration` is movie runtime vs. TV episode length, so whenever `Duration` is analysed on `All titles`, show a warning that the comparison is confounded by Format.
- Right column (`3/4` width):
  - Monospace ANOVA table (`Df`, `Sum Sq`, `Mean Sq`, `F value`, `Pr(>F)`) via `scipy.stats.f_oneway`, plus group summary stats (`n`, `Mean`, `SD`).
  - Side-by-side Boxplot across `Family`, `Teen`, and `Mature`.
  - **Tukey HSD post-hoc** (`scipy.stats.tukey_hsd`) shown only when the F-test is significant: R-style table (`diff`, `lwr`, `upr`, `p adj`) plus a pairwise-difference CI chart; the interpretation names the pairs that differ and only recommends a single top tier if it beats every other tier.
  - Bottom **Business Proposition & What This Data Means** box stating the $\alpha = 0.05$ decision and η², noting how ANOVA prevents Type I error ($\alpha$) inflation compared to multiple $t$-tests, and giving a Netflix demographic investment proposition. Formal hypotheses box at the top.

### Tab 6: Chi-Square Test
- Left column (`1/4` width, bordered card):
  - `Row Variable (Categorical)`: `Format` (default), `Origin`, `Release_Era`.
  - `Column Variable (Categorical)`: `Target_Age_Tier` (default), `Origin`, `Format`.
- Right column (`3/4` width):
  - Monospace statistical output block (`Pearson's Chi-Square Test of Independence`, formal $H_0$ and $H_a$, `X-squared`, `df`, `p-value`, and validation check confirming whether all expected cell frequencies satisfy `E_ij >= 5`).
  - Side-by-side tables for **Observed Frequencies** and **Expected Frequencies**, plus a grouped/stacked bar chart of proportions.
  - Bottom **Business Proposition & What This Data Means** box stating the $\alpha = 0.05$ decision, Cramér's V, the mix within each row category, and a portfolio-balance proposition (white-space check on the most under-represented cell). Formal hypotheses box at the top.

### Tab 7: Multiple Regression
- Left column (`1/4` width, bordered card):
  - `Outcome (Numeric)`: `IMDb_Score` (default), `Votes_Per_Year`, `Log_Votes`, `IMDb_Votes`, `Duration`.
  - `Predictors (Categorical)` multiselect: `Format`, `Origin`, `Target_Age_Tier`, `Release_Era` (all selected by default).
- Right column (`3/4` width):
  - Monospace R `lm`-style summary (OLS via numpy, dummy coding with the first level of each predictor as reference): `Estimate`, `Std. Error`, `t value`, `Pr(>|t|)`, significance codes, residual SE, R-squared, adjusted R-squared, overall F-test.
  - Coefficient plot (estimate with 95% CI per dummy term, zero line, significant terms highlighted).
  - **Interpretation** section: overall $\alpha = 0.05$ decision, % of variation explained, each significant effect phrased "holding the other variables constant", why single-variable tests can be confounded, and an association-not-causation note.

## Dependencies
- Generate `requirements.txt` with `streamlit`, `pandas`, `numpy`, `scipy`, `plotly`, and `openpyxl`.
