# Project: Statistics of Business Term Project

## Objective
Build an English-language Python + Streamlit web application (`app.py`) modeled directly on an academic R Shiny statistics lab interface (clean top navigation tabs, left parameter-selection card, monospace statistical summary box, clean distribution/comparison chart below, and automated plain-English interpretation callout at the bottom).

## Code Layout
- `app.py` — Streamlit UI only (run with `streamlit run app.py`).
- `stats_core.py` — pure logic: data loading/cleaning/fallback, statistics, R-style text blocks, interpretations. No Streamlit imports.
- `tests/test_stats_core.py` — run with `python -m pytest tests -q`.

## Data Ingestion & Cleaning (`netflix_content_strategy_data.xlsx` or `.csv`)
- No file-upload UI. Data loads automatically from the repository's `data/` folder (tracked via `data/.gitkeep`): `data/netflix_content_strategy_data.xlsx` (the team's 5-tab workbook, `pd.read_excel(..., sheet_name=None)` concatenated across all sheets), falling back to `data/netflix_clean.csv` if the `.xlsx` is absent.
- Only if neither file exists in `data/`, generate a realistic 300-row stratified fallback dataset (`np.random.seed(42)`) so every tab works immediately on launch.
- Cleaning rules on load:
  1. Drop rows where `Title` is null or equals `"10 000 timmar"` (the template example row).
  2. Drop duplicate titles (`df.drop_duplicates(subset=["Title"])`).
  3. Rename `Runtime_Mins` to `Duration` if present (`df.rename(columns={"Runtime_Mins": "Duration"}, inplace=True)`).
  4. Normalize US decimal dots in `IMDb_Score` (`astype(str).str.replace(",", ".").astype(float)`).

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
- **Research Questions** card (`RESEARCH_QUESTIONS` / `answer_research_questions()` in `stats_core.py`): 4 business hypotheses (RQ1 Origin -> IMDb_Score t-test; RQ2 Target_Age_Tier -> IMDb_Score ANOVA + Tukey; RQ3 Format x Target_Age_Tier chi-square; RQ4 Origin effect in the full regression), each with H0/Ha, test, tab name and a live decision on the current data ("Not testable with the current data" if a column is missing).
- **Data Quality & Sampling** card: cleaning log (source, rows per sheet, blank/template/duplicate rows removed, unreadable numeric values per column, final `n`; from the report filled by `clean_data`/`load_data`), missing values per column, and the `SAMPLING_NOTE` limitation (team-selected, non-random, observational sample). Show a prominent warning when demo data is in use.

### Tab 2: Variable Types
- Left column (`1/4` width, bordered card): Dropdown `Select Variable` (all 8 columns).
- Right column (`3/4` width):
  - Bordered info box displaying `Type: Numeric Variable` (with `Mean`, `Median`, `Standard Deviation`, `IQR`) or `Type: Categorical Variable` (with category counts and percentages).
  - Histogram (for numeric) or Bar Chart (for categorical).
  - Footer note (`Why This Metric?` explaining why Mean/Variance apply to numeric variables and frequencies/proportions apply to categorical variables).

### Tab 3: Moments & Distribution
- Left column (`1/4` width, bordered card): Dropdown `Select Numeric Variable` (`IMDb_Votes`, `IMDb_Score`, `Duration`, `Release_Year`).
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
  - `Grouping Variable (2 Levels)`: `Origin` (`Domestic_US` vs. `International`), `Format` (`Movie` vs. `TV_Show`), `Release_Era` (`Legacy_Pre_2018` vs. `Modern_2018_Plus`).
  - `Numeric Variable`: `IMDb_Score` (default), `Duration`, `IMDb_Votes`.
  - `Content Subset` radio: `All titles` (default), `Movies only`, `TV Shows only` — filters on `Format` before the test (hidden when the grouping variable is `Format`). `Duration` is movie runtime vs. TV episode length, so whenever `Duration` is analysed on `All titles`, show a warning that the comparison is confounded by Format.
- Right column (`3/4` width):
  - Monospace statistical output block (`Welch Two-Sample t-Test`, formal $H_0$ and $H_a$, `t`, `df`, `p-value`, `95% Confidence Interval`, and group means).
  - Side-by-side Boxplot comparing the two groups.
  - **Interpretation** section stating the $\alpha = 0.05$ decision (`Reject H0` vs. `Fail to Reject H0`) and a concrete Netflix content-budget takeaway.

### Tab 5: One-Way ANOVA
- Left column (`1/4` width, bordered card):
  - `Grouping Variable (3+ Levels)`: `Target_Age_Tier` (`Family`, `Teen`, `Mature`).
  - `Numeric Variable`: `IMDb_Score` (default), `Duration`, `IMDb_Votes`.
  - `Content Subset` radio: `All titles` (default), `Movies only`, `TV Shows only` — filters on `Format` before the test. `Duration` is movie runtime vs. TV episode length, so whenever `Duration` is analysed on `All titles`, show a warning that the comparison is confounded by Format.
- Right column (`3/4` width):
  - Monospace ANOVA table (`Df`, `Sum Sq`, `Mean Sq`, `F value`, `Pr(>F)`) via `scipy.stats.f_oneway`, plus group summary stats (`n`, `Mean`, `SD`).
  - Side-by-side Boxplot across `Family`, `Teen`, and `Mature`.
  - **Tukey HSD post-hoc** (`scipy.stats.tukey_hsd`) shown only when the F-test is significant: R-style table (`diff`, `lwr`, `upr`, `p adj`) plus a pairwise-difference CI chart; the interpretation names the pairs that differ and only recommends a single top tier if it beats every other tier.
  - **Interpretation** section stating the $\alpha = 0.05$ decision, noting how ANOVA prevents Type I error ($\alpha$) inflation compared to multiple $t$-tests, and giving a Netflix demographic investment recommendation.

### Tab 6: Chi-Square Test
- Left column (`1/4` width, bordered card):
  - `Row Variable (Categorical)`: `Format` (default), `Origin`, `Release_Era`.
  - `Column Variable (Categorical)`: `Target_Age_Tier` (default), `Origin`, `Format`.
- Right column (`3/4` width):
  - Monospace statistical output block (`Pearson's Chi-Square Test of Independence`, formal $H_0$ and $H_a$, `X-squared`, `df`, `p-value`, and validation check confirming whether all expected cell frequencies satisfy `E_ij >= 5`).
  - Side-by-side tables for **Observed Frequencies** and **Expected Frequencies**, plus a grouped/stacked bar chart of proportions.
  - **Interpretation** section stating the $\alpha = 0.05$ decision and what the association (or independence) means for Netflix's portfolio balance.

### Tab 7: Multiple Regression
- Left column (`1/4` width, bordered card):
  - `Outcome (Numeric)`: `IMDb_Score` (default), `Duration`, `IMDb_Votes`.
  - `Predictors (Categorical)` multiselect: `Format`, `Origin`, `Target_Age_Tier`, `Release_Era` (all selected by default).
- Right column (`3/4` width):
  - Monospace R `lm`-style summary (OLS via numpy, dummy coding with the first level of each predictor as reference): `Estimate`, `Std. Error`, `t value`, `Pr(>|t|)`, significance codes, residual SE, R-squared, adjusted R-squared, overall F-test.
  - Coefficient plot (estimate with 95% CI per dummy term, zero line, significant terms highlighted).
  - **Interpretation** section: overall $\alpha = 0.05$ decision, % of variation explained, each significant effect phrased "holding the other variables constant", why single-variable tests can be confounded, and an association-not-causation note.

## Dependencies
- Generate `requirements.txt` with `streamlit`, `pandas`, `numpy`, `scipy`, `plotly`, and `openpyxl`.
