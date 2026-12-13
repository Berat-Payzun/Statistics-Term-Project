# Project: Statistics of Business Term Project

## Objective
Build an English-language Python + Streamlit web application (`app.py`) modeled directly on an academic R Shiny statistics lab interface (clean top navigation tabs, left parameter-selection card, monospace statistical summary box, clean distribution/comparison chart below, and automated plain-English interpretation callout at the bottom).

## Code Layout
- `app.py` — Streamlit UI only (run with `streamlit run app.py`).
- `stats_core.py` — pure logic: data loading/cleaning (no synthetic fallback), statistics, R-style text blocks, interpretations. No Streamlit imports.
- `tests/test_stats_core.py` — unit tests for `stats_core.py`; `tests/fixtures/interpretation_snapshot.json` guards that interpretation text keeps its meaning.
- `tests/test_app_smoke.py` — runs `app.py` with Streamlit's `AppTest` and checks the page structure.
- Run all tests with `python -m pytest tests -q`.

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

## Standard Test-Page Layout (`Two-Sample t-Test`, `One-Way ANOVA`, `Chi-Square Test`, `Multiple Regression`)
Every test page reads top to bottom in five numbered steps (`test_page_slots()` in `app.py` creates the containers in this order):
1. **① Question** (full width): the research question the current selections answer (`match_research_question`; only on `All titles`), with its "why it matters" line; otherwise an "Exploring: …" sentence.
2. **② Hypotheses** (full width): $H_0$ and $H_a$ rendered with `st.latex` for the current selections (e.g. $H_0: \mu_{\text{US}} = \mu_{\text{International}}$), a plain-English line for each, and $\alpha = 0.05$. Built by `t_test_hypotheses` / `anova_hypotheses` / `chi_square_hypotheses` / `regression_hypotheses`.
3. Left parameter card (`1/4`) beside **③ Assumptions** (`3/4`): ✅ / ⚠️ / ℹ️ checklist (see Assumption Checks) with a "Show diagnostic plots" expander (normal Q-Q plots; residuals vs. fitted for regression).
4. **④ Result** (full width): monospace output (`st.code`) and Plotly chart (plus Tukey HSD / observed vs. expected tables / coefficient plot as specified below).
5. **⑤ Meaning — "Business Proposition & What This Data Means"** (`st.container(border=True)`), from `interpret_t_test` / `interpret_anova` / `interpret_chi_square` / `interpret_regression`, each returning `{"bottom", "means", "proposition", "learn_more"}`:
   - Decision badge: green "Reject H0: evidence of a difference/association" or grey "Fail to reject H0: no evidence of a difference/association".
   - **Bottom line:** one sentence starting "Yes:" or "No:" (`plain_answer`).
   - **What This Data Means:** decision at α = 0.05, group means/proportions, practical magnitude (Cohen's d, η², Cramér's V).
   - **Actionable Business Proposition for Netflix:** adapts to Reject vs. Fail to Reject, and cross-checks quality (mean `IMDb_Score`) against age-adjusted demand (median `Votes_Per_Year`) via `quality_demand_profile` before recommending a budget/licensing/targeting shift.
   - **Learn more** expander: teaching notes (why ANOVA instead of multiple t-tests, skew note, why single-variable tests can be confounded).
- If a test cannot run (e.g. the same variable for row and column), the page shows ① and ② and a warning under ④; ③ and ⑤ are not rendered.
- `Variable Types` and `Moments & Distribution` end with a **"Key Takeaways & What This Means"** box (`variable_takeaways` / `moments_takeaways`), including why `Log_Votes` compresses the viral outliers of `IMDb_Votes`.

## Assumption Checks
Built in `stats_core.py` (`t_test_assumptions`, `anova_assumptions`, `chi_square_assumptions`, `regression_assumptions`); each check is `{"name", "status": "ok" | "warn" | "info", "detail"}`.
- **Independence** (all tests, ℹ️): justified by the sampling design (each title once, separate productions); not testable from the data.
- **Normality** (`normality_check`; per group for the t-test, residuals for ANOVA and regression): Shapiro-Wilk p, n and skewness.
  - ✅ if every p ≥ 0.05.
  - ✅ "OK by the Central Limit Theorem" if p < 0.05 but every n ≥ 30 and |skew| < 2.
  - ⚠️ if |skew| ≥ 2, or if p < 0.05 with any n < 30.
  - ℹ️ if n < 3 or the values are constant.
- **Equal variances** (Levene): always ✅ for the t-test (Welch's test does not require it). For ANOVA, ✅ if p ≥ 0.05, else ⚠️ plus **Welch's ANOVA** (`welch_anova`) as a robustness check, stating whether it agrees with the F-test.
- **Outliers / group sizes** (ℹ️): 1.5×IQR outlier counts (t-test); smallest group and largest/smallest SD ratio (ANOVA).
- **Chi-square:** expected counts E_ij ≥ 5 (✅ / ⚠️), independence, categorical data.
- **Regression:** constant variance via Breusch-Pagan (✅ if p ≥ 0.05, else ⚠️), multicollinearity via adjusted generalised VIF per predictor, GVIF^(1/(2·df)) (`generalized_vif`; ✅ if all < √5 ≈ 2.24, the equivalent of VIF < 5, else ⚠️; always 1.0 for a single predictor), linearity ℹ️ (all predictors are dummies).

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
- **How to read this app** card at the top: three bullets (pick a tab and read ① → ⑤; green badge = significant at α = 0.05, grey = no evidence; the research questions say which tab and selections answer each one).
- **Research Questions** card (`RESEARCH_QUESTIONS` / `answer_research_questions()` in `stats_core.py`), headed by `RQ_METHOD_NOTE` (questions chosen for business relevance before results; Holm correction because 13 questions are tested). One expander per theme in `RQ_THEMES`; each row shows #, Question, Why it matters, Tab, Selections, a one-sentence Answer ("Yes:" / "No:"), the Result at α = 0.05, and "Survives Holm?" (`holm_adjust`). "Not testable with the current data" if a column is missing.
  - **Quality:** RQ1 Format → IMDb_Score (t-test); RQ2 Origin → IMDb_Score (t-test); RQ3 Release_Era → IMDb_Score (t-test); RQ4 Target_Age_Tier → IMDb_Score (ANOVA + Tukey).
  - **Audience demand:** RQ5 Origin → Log_Votes (t-test); RQ6 Format → Log_Votes (t-test); RQ7 Target_Age_Tier → Log_Votes (ANOVA); RQ8 Release_Era → Votes_Per_Year (t-test, age-adjusted).
  - **Portfolio mix:** RQ9 Release_Era × Origin; RQ10 Origin × Target_Age_Tier; RQ11 Format × Target_Age_Tier (chi-square).
  - **Drivers together:** RQ12 IMDb_Score and RQ13 Log_Votes on all four predictors (multiple regression).
- **Glossary** expander (`GLOSSARY`): one plain sentence each for H0/Ha, α, p-value, confidence interval, effect size, Welch's t-test, Tukey HSD, Central Limit Theorem, skewness, kurtosis.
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
  - Follows the Standard Test-Page Layout. The ⑤ Meaning box gives the overall $\alpha = 0.05$ decision, % of variation explained, and each significant effect phrased "holding the other variables constant". Why single-variable tests can be confounded, and the association-not-causation note, sit under "Learn more".

## Dependencies
- Generate `requirements.txt` with `streamlit`, `pandas`, `numpy`, `scipy`, `plotly`, and `openpyxl`.
