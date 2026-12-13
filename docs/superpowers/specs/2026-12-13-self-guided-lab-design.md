# Self-Guided Statistics Lab — Design

Date: 2026-12-13 · Status: draft for approval

## Intent

The app is read **without a presenter**: a reader opens it and clicks through on their own. Each page
must explain itself to two kinds of reader: someone fluent in statistics who checks the methods, and a
student who knows only the basics. The work has three parts:

1. Replace the 4 research questions with a fuller set that is meaningful for Netflix, built only from the
   variables we already have.
2. Add **assumption checks** to every inferential test.
3. Make the pages clean and consistent **without changing the meaning** of any result, decision or
   recommendation.

## Goals

- A reader can open any test page and follow one fixed order: **Question → Hypotheses → Assumptions →
  Result → Meaning**.
- Every research question states why it matters to Netflix, which test answers it, which tab to open, and
  the live answer.
- Assumption checks give a clear ✅ / ⚠️ verdict per assumption, in plain words, with the numbers behind it.

## Non-goals

- No data or title fixes. The known misclassified Formats and numbered titles stay as they are
  (out of scope for this change).
- No new tabs; keep exactly the 7 tabs in `CLAUDE.md` (approach A).
- No new dependencies. scipy already has Shapiro-Wilk and Levene; VIF and Breusch-Pagan are a few lines of
  numpy.
- No change to any existing statistic, decision or business proposition text beyond reformatting.

## Anti-goals (failure even if it "works")

- Research questions picked because they came out significant. Questions come from business
  logic; null results stay in and are reported as answers.
- Walls of text. The first thing a reader sees in each Meaning box is a one-sentence bottom line.
- Assumption checks that cry wolf. With n = 216, Shapiro-Wilk flags trivial deviations, so verdicts must
  weigh sample size (CLT) and skew, not the p-value alone.

## Constraints

- Logic stays in `stats_core.py` (no Streamlit); UI stays in `app.py`; tests in `tests/test_stats_core.py`.
- α = 0.05 everywhere. Real data only (`data/STA TP.xlsx`, n = 300).
- Variables available: numeric `IMDb_Score`, `IMDb_Votes`, `Log_Votes`, `Votes_Per_Year`, `Duration`,
  `Release_Year`; categorical `Format`, `Target_Age_Tier`, `Origin`, `Release_Era`.

## Approaches considered

| | Approach | Trade-off | Outcome |
|---|---|---|---|
| **A** | Keep 7 tabs; same 5-step order on every test page; research questions in Overview, grouped by theme | Smallest change; keeps the required 7-tab lab structure | **Chosen** |
| B | A plus an 8th "Research Findings" story tab | Friendlier for a reader alone, but breaks the 7-tab spec and duplicates content | Not chosen |
| C | One page per research question instead of per test | Easiest to read, but drops the "statistics lab" structure the assignment is modelled on | Ruled out |

## Design

### 1. Research questions (Overview)

These replace `RESEARCH_QUESTIONS` / `answer_research_questions()`. They are grouped into 4 business themes,
and each has: id, theme, question, **why it matters to Netflix** (one line), H0/Ha, test, tab, the exact
selections to make on that tab, and a live result.

**Theme A: Quality (IMDb_Score). Where should production and licensing money go for better-rated content?**

| # | Question | Test (tab · selections) |
|---|---|---|
| RQ1 | Do TV Shows and Movies differ in average IMDb score? | t-test · Format, IMDb_Score |
| RQ2 | Do US and International titles differ in average IMDb score? | t-test · Origin, IMDb_Score |
| RQ3 | Are recent titles (2018+) rated differently from library titles (pre-2018)? | t-test · Release_Era, IMDb_Score |
| RQ4 | Does average IMDb score differ across the Family, Teen and Mature tiers? | ANOVA + Tukey · Target_Age_Tier, IMDb_Score |

**Theme B: Audience demand. Which titles attract more viewers' attention?**
Log_Votes is the demand measure because raw votes are extremely skewed. For the era question,
Votes_Per_Year is used, because raw votes favour older titles that have had more years to collect votes.

| # | Question | Test (tab · selections) |
|---|---|---|
| RQ5 | Do US titles attract a larger audience (Log_Votes) than International titles? | t-test · Origin, Log_Votes |
| RQ6 | Do Movies and TV Shows differ in audience size (Log_Votes)? | t-test · Format, Log_Votes |
| RQ7 | Does audience size (Log_Votes) differ across age tiers? | ANOVA · Target_Age_Tier, Log_Votes |
| RQ8 | Do recent titles draw more votes per year than library titles? | t-test · Release_Era, Votes_Per_Year |

**Theme C: Portfolio mix. Is the catalog balanced, and is it shifting?**

| # | Question | Test (tab · selections) |
|---|---|---|
| RQ9 | Has the catalog shifted toward International content in recent years? | Chi-square · Release_Era × Origin |
| RQ10 | Is a title's origin related to the audience tier it targets? | Chi-square · Origin × Target_Age_Tier |
| RQ11 | Is Format related to the audience tier? | Chi-square · Format × Target_Age_Tier |

**Theme D: Drivers together. What still matters when everything is considered at once?**

| # | Question | Test (tab · selections) |
|---|---|---|
| RQ12 | Which characteristics drive IMDb score once the others are held constant? | Regression · IMDb_Score, all 4 predictors |
| RQ13 | Which characteristics drive audience size (Log_Votes) once the others are held constant? | Regression · Log_Votes, all 4 predictors |

**Overview presentation.** There is one expandable card per theme, with a compact table inside: # · Question ·
Why it matters · Test & tab · Result · Plain answer. The plain answer is one sentence, e.g. "Yes: TV Shows
score about 1.1 points higher". Above the cards is a short note on method: *"Questions were chosen for
business relevance before looking at results; some answers are 'no difference', which is itself useful.
Testing 13 questions raises the chance that at least one result is a false positive, so the table also shows
which results survive a Holm correction."*

For RQ12/RQ13 the result reports the overall F-test and lists the significant terms.

Design decision: the Holm correction is applied to the 13 headline p-values (overall F for regressions) and
shown as a "Survives Holm?" column.

The **CLAUDE.md** RQ section is updated to describe this new set. Lines with RQ1–RQ4 elsewhere in
CLAUDE.md are updated to match.

### 2. Standard test-page order (t-test, ANOVA, chi-square, regression)

```
① Question     "This page answers RQ1 — Do TV Shows and Movies differ in average IMDb score?"
                (or, if the selections match no RQ: "Exploring: does <value> differ by <group>?")
② Hypotheses   existing Formal Hypotheses box (regression gets one too: H0: all β = 0 vs Ha: at least one β ≠ 0)
   [left card: parameters]
③ Assumptions  ✅ / ⚠️ checklist (new, see §3), with a "Show diagnostic plots" expander
④ Result       existing monospace output + chart, unchanged (+ Tukey on ANOVA)
⑤ Meaning      Business Proposition & What This Data Means box:
                 - Bottom line (new): one sentence, with a coloured decision badge
                   (green "Reject H0 — evidence of a difference/association";
                    grey "Fail to reject H0 — no evidence of a difference/association")
                 - What This Data Means  (existing text, unchanged in meaning)
                 - Actionable Business Proposition for Netflix (existing text, unchanged)
                 - "Learn more" expander: the existing teaching notes
                   (why ANOVA not multiple t-tests, skew note, single-variable confounding note)
```

Each section gets a small numbered header (① Question … ⑤ Meaning), so the reading order is obvious.

The regression tab adopts the same order. Its existing interpretation is split into Bottom line / What This
Data Means / Proposition / Learn more, with the content unchanged.

### 3. Assumption checks

New `stats_core` functions return a list of checks `{name, status: "ok" | "warn" | "info", detail}`, plus
data for plots. The UI renders each as a row: icon · assumption · verdict · numbers.

**Two-sample t-test (Welch)**
- Independence (info): each title appears once (duplicates removed); titles are separate productions.
  Justified by design, not testable.
- Normality per group: Shapiro-Wilk p per group, n per group, skewness.
  - ✅ if every group has p ≥ .05.
  - ✅ "OK by CLT" if p < .05 but every n ≥ 30 and |skew| < 2.
  - ⚠️ if any n < 30 with p < .05, or |skew| ≥ 2. In that case, suggest Log_Votes (or a Movies/TV subset).
- Equal variances (info): Levene p. Always ✅ for this test, with the note "Welch's t-test does not require
  equal variances."
- Outliers (info): number of 1.5×IQR outliers per group.

**One-way ANOVA**
- Independence (info): as above.
- Normality of residuals: Shapiro-Wilk on residuals (value − group mean), with the same verdict rules as
  the t-test, using group n.
- Equal variances: Levene. ✅ if p ≥ .05. Otherwise ⚠️, and also report **Welch's ANOVA** (F, df, p) as a
  robustness check, with whether it agrees with the standard F-test.
- Group sizes (info): smallest n, and the largest/smallest SD ratio.

**Chi-square**
- Expected counts E_ij ≥ 5: moves from the output block into the checklist. The output block keeps its line.
- Independence of observations (info): each title counted once.
- Categorical data (info): both variables are categorical counts.

**Multiple regression**
- Independence (info).
- Normality of residuals: Shapiro-Wilk on residuals plus n, with CLT wording as above.
- Constant variance (homoscedasticity): Breusch-Pagan test via an auxiliary regression of squared residuals
  on the same dummies. ✅ if p ≥ .05, else ⚠️ with "standard errors may be off; treat borderline p-values
  with caution".
- Multicollinearity: VIF per predictor term. ✅ if all < 5, ⚠️ if any ≥ 5.
- Linearity (info): all predictors are categorical dummies, so linearity is not a concern.

**Diagnostic plots** (inside the expander): a normal Q-Q plot (per group for t/ANOVA, residuals for
regression) and residuals vs fitted for regression.

Each check's wording names the consequence in plain words, e.g. "Normality is not perfect, but with 216
titles the Central Limit Theorem makes the t-test reliable."

### 4. Readability pass (meaning unchanged)

- **Overview** top-to-bottom order:
  1. Title + one-line purpose + n.
  2. "How to read this app": 3 bullets (pick a tab → read ①–⑤ top to bottom → green badge = significant
     at α = 0.05).
  3. Research questions by theme.
  4. Data quality & sampling.
  5. Data preview.
- A **Glossary** expander in Overview: H0/Ha, α, p-value, confidence interval, effect size (Cohen's d, η²,
  Cramér's V), Welch, Tukey, CLT, skewness, kurtosis. One plain sentence each.
- Long paragraphs in the proposition text become short bullet points where they already list several facts.
  No new claims, no removed claims.
- Variable Types and Moments & Distribution keep their content. They get a one-line "What this page shows"
  caption at the top.

## Testing

- Unit tests for every new check function on the real data. They cover:
  - Shapiro/Levene values match scipy.
  - Welch ANOVA matches a hand computation.
  - VIF is 1 for a single predictor.
  - Breusch-Pagan returns a valid p.
  - CLT verdict logic, tested on small synthetic arrays.
- RQ table: 13 rows, every result testable on the real data; Holm column monotone and ≥ raw p.
- An existing-text regression guard: the current interpretation strings (means/proposition) are unchanged
  apart from formatting.
- The full AppTest sweep of every tab and widget combination passes with no exceptions.

## Left to implementation

- Exact wording of each "why it matters" line and each plain-answer sentence (must follow the live result).
- Visual styling of badges and checklist rows, within the existing light academic theme.
- How RQ-matching is detected from the current selections (a lookup on test + variables + subset = All titles).
