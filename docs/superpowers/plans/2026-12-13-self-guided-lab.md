# Self-Guided Statistics Lab Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Make every page of the Streamlit lab self-explanatory to a reader working alone. The work has four parts:
1. 13 business research questions.
2. Assumption checks on every inferential test.
3. A fixed ① Question → ② Hypotheses → ③ Assumptions → ④ Result → ⑤ Meaning order on every test page.
4. A readability pass that keeps every result's meaning unchanged.

**Architecture:** All statistics and text are built in `stats_core.py`, which has no Streamlit imports:
- new assumption-check functions;
- the research-question registry and answers;
- bottom-line sentences;
- the glossary.

`app.py` only lays the new pieces out in the existing 7 tabs.

**Tech Stack:** Python, Streamlit, pandas, numpy, scipy (`stats.shapiro`, `stats.levene`, `stats.f`, `stats.chi2`, `stats.probplot`), Plotly, pytest, `streamlit.testing.v1.AppTest`.

**Spec:** `docs/superpowers/specs/2026-12-13-self-guided-lab-design.md`

## Global Constraints

- α = 0.05 everywhere (`sc.ALPHA`).
- Keep exactly 7 tabs: `Overview`, `Variable Types`, `Moments & Distribution`, `Two-Sample t-Test`, `One-Way ANOVA`, `Chi-Square Test`, `Multiple Regression`.
- No new dependencies: only `requirements.txt` packages (`streamlit`, `pandas`, `numpy`, `scipy`, `plotly`, `openpyxl`).
- `stats_core.py` has no Streamlit imports.
- Real data only: `data/STA TP.xlsx`, sheet `Sayfa1`, n = 300. No data or title corrections in this change.
- No change to any existing statistic, decision, or business-proposition claim. Text may be reformatted or moved into a "Learn more" expander, but not added to or removed from.
- Research questions are defined by business relevance. Null results stay in the table as answers.
- Assumption verdicts are `"ok"`, `"warn"` or `"info"`. Normality verdicts weigh n and skew, not the Shapiro p-value alone.
- Repository text is neutral, written for any reader. No references to specific people.
- Run tests with `python -m pytest tests -q` from the repository root.

## Review Focus

1. **A Content Subset leaves a group with fewer than 3 values.** Shapiro-Wilk needs n ≥ 3, so the check must report "too few values to test" with status `"info"`, not raise. Pinned in Task 1 (`test_normality_check_small_group`).
2. **A group whose values are all identical** (zero variance). Levene and Shapiro return nan or warn; the check must return status `"info"` with a readable detail. Pinned in Task 1 (`test_checks_handle_constant_group`).
3. **Chi-square row variable equals column variable.** The test raises a `ValueError` and the page shows a warning. The assumptions and meaning sections must not render. Pinned in Task 4 (`test_app_chi_same_variable_has_no_meaning_box`).
4. **Regression with a single predictor.** VIF is undefined, so it must report 1.0 for every term, with status `"ok"`. Pinned in Task 1 (`test_vif_single_predictor`).
5. **Selections that match no research question** (e.g. Duration, or a Movies-only subset). The ① Question box shows the "Exploring: …" sentence, not a wrong RQ. Pinned in Task 2 (`test_match_research_question`).

---

## File Structure

| File | Responsibility | Change |
|---|---|---|
| `stats_core.py` | Assumption checks, RQ registry and answers, bottom lines, glossary | Modify |
| `app.py` | Layout of the 5-step test pages, Overview restructure | Modify |
| `tests/test_stats_core.py` | Unit tests for the new logic | Modify |
| `tests/test_app_smoke.py` | AppTest smoke test of every tab | Create |
| `tests/fixtures/interpretation_snapshot.json` | Interpretation text before the change (meaning guard) | Create |
| `CLAUDE.md` | Project spec kept in step with the app | Modify |

Check dicts used throughout: `{"name": str, "status": "ok" | "warn" | "info", "detail": str}`.

---

### Task 1: Assumption-check functions

**Files:**
- Modify: `stats_core.py` (new section `# ------------------------------------------------ assumption checks`, placed after `tukey_hsd`; `ols_regression` gains result keys)
- Test: `tests/test_stats_core.py`

**Interfaces:**
- Consumes: `_groups(df, group, value, min_n)`, `ols_regression(df, outcome, predictors)`, `chi_square(df, row, col)` (existing).
- Produces:
  - `normality_check(pvals: list[float], ns: list[int], skews: list[float], label: str) -> dict`: one check dict.
  - `t_test_assumptions(df, group: str, value: str) -> dict`: `{"checks": list[dict], "qq": dict[str, np.ndarray]}`. `qq` maps group level → values.
  - `welch_anova(df, group: str, value: str) -> dict`: `{"F": float, "df1": float, "df2": float, "p": float}`.
  - `anova_assumptions(df, group: str, value: str) -> dict`: `{"checks": list[dict], "qq": {"Residuals": np.ndarray}, "welch": dict | None}`. `welch` is set only when Levene p < α.
  - `chi_square_assumptions(r: dict) -> dict`: `{"checks": list[dict]}`.
  - `regression_assumptions(r: dict) -> dict`: `{"checks": list[dict], "qq": {"Residuals": np.ndarray}, "fitted": np.ndarray, "resid": np.ndarray, "vif": pd.Series}`.
  - `ols_regression` result gains keys `"X": np.ndarray`, `"y": np.ndarray`, `"fitted": np.ndarray`, `"resid": np.ndarray`.

- [ ] **Step 1: Write the failing tests**

```python
def test_normality_check_rules():
    assert sc.normality_check([0.2, 0.4], [40, 50], [0.1, 0.3], "x")["status"] == "ok"
    clt = sc.normality_check([0.001, 0.01], [40, 50], [0.8, 1.2], "x")
    assert clt["status"] == "ok" and "Central Limit Theorem" in clt["detail"]
    assert sc.normality_check([0.001], [20], [0.5], "x")["status"] == "warn"        # n < 30
    assert sc.normality_check([0.001, 0.001], [40, 50], [2.5, 0.2], "x")["status"] == "warn"  # |skew| >= 2

def test_normality_check_small_group():
    out = sc.t_test_assumptions(pd.DataFrame({"G": ["a", "a", "b", "b", "b"], "V": [1.0, 2, 3, 4, 6]}), "G", "V")
    norm = next(c for c in out["checks"] if c["name"].startswith("Normality"))
    assert norm["status"] == "info" and "too few" in norm["detail"]

def test_checks_handle_constant_group():
    df = pd.DataFrame({"G": ["a"] * 5 + ["b"] * 5, "V": [3.0] * 5 + [1, 2, 3, 4, 5]})
    out = sc.t_test_assumptions(df, "G", "V")
    assert all(c["status"] in {"ok", "warn", "info"} for c in out["checks"])

def test_t_test_assumptions_real(demo):
    out = sc.t_test_assumptions(demo, "Format", "IMDb_Score")
    names = [c["name"] for c in out["checks"]]
    assert names == ["Independence", "Normality (per group)", "Equal variances", "Outliers"]
    lev = next(c for c in out["checks"] if c["name"] == "Equal variances")
    assert lev["status"] == "ok" and "Welch" in lev["detail"]
    p = stats.levene(*[demo.loc[demo.Format == f, "IMDb_Score"] for f in ["Movie", "TV Show"]]).pvalue
    assert f"{p:.4f}" in lev["detail"]
    assert set(out["qq"]) == {"Movie", "TV Show"}

def test_welch_anova_hand_computation():
    g = [np.array([1.0, 2, 3, 4]), np.array([2.0, 4, 6, 8, 10]), np.array([5.0, 5.5, 6, 6.5])]
    df = pd.DataFrame({"G": ["a"] * 4 + ["b"] * 5 + ["c"] * 4, "V": np.concatenate(g)})
    w = np.array([x.size / x.var(ddof=1) for x in g]); m = np.array([x.mean() for x in g])
    mw = (w * m).sum() / w.sum(); k = 3
    lam = (((1 - w / w.sum()) ** 2) / np.array([x.size - 1 for x in g])).sum()
    F = ((w * (m - mw) ** 2).sum() / (k - 1)) / (1 + 2 * (k - 2) / (k ** 2 - 1) * lam)
    r = sc.welch_anova(df, "G", "V")
    assert r["F"] == pytest.approx(F) and r["df1"] == 2 and r["df2"] == pytest.approx((k ** 2 - 1) / (3 * lam))

def test_anova_assumptions_real(demo):
    out = sc.anova_assumptions(demo, "Target_Age_Tier", "IMDb_Score")
    assert [c["name"] for c in out["checks"]] == ["Independence", "Normality (residuals)", "Equal variances", "Group sizes"]
    assert out["welch"] is None  # Levene p > 0.05 on the real data

def test_chi_square_assumptions(demo):
    out = sc.chi_square_assumptions(sc.chi_square(demo, "Format", "Target_Age_Tier"))
    assert [c["name"] for c in out["checks"]] == ["Expected counts ≥ 5", "Independence", "Categorical data"]
    assert out["checks"][0]["status"] == "ok"

def test_vif_single_predictor(demo):
    out = sc.regression_assumptions(sc.ols_regression(demo, "IMDb_Score", ["Format"]))
    assert (out["vif"] == 1.0).all()
    assert next(c for c in out["checks"] if c["name"] == "Multicollinearity")["status"] == "ok"

def test_regression_assumptions_real(demo):
    r = sc.ols_regression(demo, "IMDb_Score", sc.REGRESSION_PREDICTORS)
    out = sc.regression_assumptions(r)
    assert [c["name"] for c in out["checks"]] == ["Independence", "Normality (residuals)",
                                                  "Constant variance", "Multicollinearity", "Linearity"]
    assert len(out["vif"]) == 5 and (out["vif"] >= 1).all()
    assert np.allclose(r["fitted"] + r["resid"], r["y"])
```

- [ ] **Step 2: Run the tests to verify they fail**

Run: `python -m pytest tests -q -k "normality or assumptions or welch_anova or vif or constant"`
Expected: FAIL with `AttributeError: module 'stats_core' has no attribute ...`

- [ ] **Step 3: Implement the functions in `stats_core.py`**

Rules the tests do not fully pin:
- **`normality_check`:**
  - `"info"` "too few values to test (n < 3)" if any n < 3.
  - `"ok"` if every p ≥ α.
  - `"warn"` if any |skew| ≥ 2, or if (any p < α and any n < 30).
  - Otherwise `"ok"`, with detail containing "Central Limit Theorem".
  - The detail always lists `n`, Shapiro `p` and skewness per group.
- **Shapiro on constant data** returns nan or warns. Wrap calls in `np.errstate` / `warnings.catch_warnings()`; a nan p becomes status `"info"` with "values are constant, test not applicable".
- **Independence** (`"info"`), exact detail: "Each title appears once (duplicates removed) and titles are separate productions; this is justified by the sampling design and cannot be tested from the data."
- **t-test equal variances:**
  - status is always `"ok"`;
  - detail: `f"Levene p = {p:.4f}. Welch's t-test does not require equal variances, so the result is valid either way."`
- **Outliers** (`"info"`): count of 1.5×IQR outliers per group.
- **ANOVA:**
  - normality uses residuals (value − group mean), with each group's n for the CLT rule;
  - equal variances is `"ok"` if Levene p ≥ α, else `"warn"` and set `welch`;
  - group sizes (`"info"`) gives the smallest n and the largest/smallest SD ratio.
- **Welch ANOVA**, with wⱼ = nⱼ/sⱼ², weighted mean m̄ = Σwⱼmⱼ / Σwⱼ, k groups:
  - Λ = Σ(1 − wⱼ/Σw)² / (nⱼ − 1);
  - F = [Σwⱼ(mⱼ − m̄)² / (k − 1)] / [1 + 2(k − 2)Λ / (k² − 1)];
  - df1 = k − 1; df2 = (k² − 1) / (3Λ);
  - p = `stats.f.sf(F, df1, df2)`.
- **Chi-square:** status `"ok"` if `r["valid"]` else `"warn"`, with the detail including min E_ij.
- **Regression:**
  - Breusch-Pagan: regress `resid**2` on `X` by `np.linalg.lstsq`; LM = n·R²; p = `stats.chi2.sf(LM, X.shape[1] - 1)`. Status `"ok"` if p ≥ α, else `"warn"` with "standard errors may be off; treat borderline p-values with caution".
  - VIF per non-intercept column: regress that column on the other columns (intercept included); VIF = 1/(1 − R²). With one dummy column, VIF = 1.0. The Series is indexed by term name. Status `"ok"` if all < 5, else `"warn"`.
  - Linearity (`"info"`): "All predictors are categorical dummies, so a straight-line (linearity) assumption does not apply."
- **`ols_regression`:** store `X`, `y`, `fitted = X @ beta`, `resid` in the result dict. The text output is unchanged.

- [ ] **Step 4: Run the tests to verify they pass**

Run: `python -m pytest tests -q`
Expected: all tests pass (24 existing + 10 new).

- [ ] **Step 5: Commit**

```bash
git add stats_core.py tests/test_stats_core.py
git commit -m "feat: assumption checks for t-test, ANOVA, chi-square and regression"
```

---

### Task 2: Research-question registry, answers and Holm correction

**Files:**
- Modify: `stats_core.py` (replace `RESEARCH_QUESTIONS` and `answer_research_questions`; add `holm_adjust`, `plain_answer`, `match_research_question`, `RQ_THEMES`, `RQ_METHOD_NOTE`)
- Test: `tests/test_stats_core.py` (replace `test_research_questions`; adjust the `answer_research_questions` line in `test_p_value_wording`)

**Interfaces:**
- Consumes: `welch_t_test`, `one_way_anova`, `tukey_hsd`, `chi_square`, `ols_regression` (existing).
- Produces:
  - `RESEARCH_QUESTIONS: list[dict]`. Keys: `id`, `theme`, `question`, `why`, `kind` (`"t"|"anova"|"chi"|"reg"`), `tab`, `params` (dict), `hypotheses`.
  - `RQ_THEMES: dict[str, str]`: theme name → one-line theme purpose.
  - `RQ_METHOD_NOTE: str`.
  - `holm_adjust(pvals: list[float]) -> np.ndarray`.
  - `plain_answer(kind: str, r: dict) -> str`: one sentence starting "Yes:" or "No:".
  - `match_research_question(kind: str, params: dict, subset: str = "All titles") -> dict | None`.
  - `answer_research_questions(df) -> pd.DataFrame`, columns `["#", "Theme", "Question", "Why it matters", "Test", "Tab", "Selections", "p", "Result (α = 0.05)", "Survives Holm?", "Answer"]`.

Registry contents. `params` keys: t/anova `{"group", "value"}`; chi `{"row", "col"}`; reg `{"outcome", "predictors"}`.

| id | theme | kind · params | why (exact copy) |
|---|---|---|---|
| RQ1 | Quality | t · Format, IMDb_Score | Decides how to split production capital between films and series. |
| RQ2 | Quality | t · Origin, IMDb_Score | Tests whether US licensing buys better-rated content than international deals. |
| RQ3 | Quality | t · Release_Era, IMDb_Score | Weighs new releases against licensing the back-catalog. |
| RQ4 | Quality | anova · Target_Age_Tier, IMDb_Score | Shows whether any audience tier is a quality leader worth prioritising. |
| RQ5 | Audience demand | t · Origin, Log_Votes | Tests whether US titles still draw bigger audiences than international ones. |
| RQ6 | Audience demand | t · Format, Log_Votes | Compares the audience pull of films and series. |
| RQ7 | Audience demand | anova · Target_Age_Tier, Log_Votes | Shows which audience tier attracts the most attention. |
| RQ8 | Audience demand | t · Release_Era, Votes_Per_Year | Checks whether new titles earn more yearly engagement than older ones (age-adjusted). |
| RQ9 | Portfolio mix | chi · Release_Era × Origin | Reveals whether the catalog has shifted toward international content. |
| RQ10 | Portfolio mix | chi · Origin × Target_Age_Tier | Shows whether US and international titles serve different audiences. |
| RQ11 | Portfolio mix | chi · Format × Target_Age_Tier | Shows whether films and series target different audiences. |
| RQ12 | Drivers together | reg · IMDb_Score, all 4 predictors | Separates real quality drivers from side effects of the catalog mix. |
| RQ13 | Drivers together | reg · Log_Votes, all 4 predictors | Separates real demand drivers from side effects of the catalog mix. |

Question wording follows the spec §1 tables verbatim.

`RQ_THEMES`:
- Quality: "Where should production and licensing money go for better-rated content?"
- Audience demand: "Which titles attract more viewers' attention?"
- Portfolio mix: "Is the catalog balanced, and is it shifting?"
- Drivers together: "What still matters when everything is considered at once?"

`RQ_METHOD_NOTE` (exact copy): "Questions were chosen for business relevance before looking at results; some answers are 'no difference', which is itself useful. Testing 13 questions raises the chance that at least one result is a false positive, so the table also shows which results survive a Holm correction."

`plain_answer` templates (numbers from the result dict):
- **t:**
  - significant: `"Yes: {hi} titles average {m_hi} vs. {m_lo} for {lo} ({value})."`
  - not significant: `"No: {value} is similar for {g1} ({m1}) and {g2} ({m2})."`
- **anova:**
  - significant: `"Yes: {value} differs by {group}; {top} highest ({m}), {bottom} lowest ({m})."`
  - not significant: `"No: {value} is similar across {levels joined by ', '}."`
- **chi:**
  - significant: `"Yes: the {col} mix differs by {row} (Cramér's V = {v:.2f})."`
  - not significant: `"No: the {col} mix is similar across {row} categories."`
- **reg:**
  - significant overall: `"Yes: together they explain {r2:.0%} of {outcome}; significant: {terms}."` Terms are coefficient names with p < α, or "none individually".
  - not significant: `"No: these characteristics do not explain {outcome}."`
- Numbers use `_fmt_val`.

- [ ] **Step 1: Write the failing tests**

```python
def test_holm_adjust():
    adj = sc.holm_adjust([0.01, 0.04, 0.03])
    assert np.allclose(adj, [0.03, 0.06, 0.06])
    raw = np.array([0.2, 0.001, 0.04, 0.5])
    adj = sc.holm_adjust(raw)
    assert (adj >= raw).all() and (adj <= 1).all()

def test_research_questions(demo):
    rq = sc.answer_research_questions(demo)
    assert list(rq["#"]) == [f"RQ{i}" for i in range(1, 14)]
    assert set(rq["Theme"]) == set(sc.RQ_THEMES)
    assert not rq["Result (α = 0.05)"].str.contains("Not testable").any()
    assert rq["Answer"].str.match(r"^(Yes|No):").all()
    assert (rq["p"] >= 0).all()
    assert rq.loc[rq["#"] == "RQ1", "Answer"].iloc[0].startswith("Yes: TV Show")
    assert rq.loc[rq["#"] == "RQ2", "Answer"].iloc[0].startswith("No:")
    missing = sc.answer_research_questions(demo.drop(columns=["Origin"]))
    assert missing.loc[missing["#"] == "RQ2", "Result (α = 0.05)"].iloc[0].startswith("Not testable")

def test_match_research_question():
    assert sc.match_research_question("t", {"group": "Format", "value": "IMDb_Score"})["id"] == "RQ1"
    assert sc.match_research_question("t", {"group": "Format", "value": "IMDb_Score"}, "Movies only") is None
    assert sc.match_research_question("t", {"group": "Origin", "value": "Duration"}) is None
    assert sc.match_research_question("chi", {"row": "Release_Era", "col": "Origin"})["id"] == "RQ9"
    assert sc.match_research_question("reg", {"outcome": "Log_Votes",
                                              "predictors": list(sc.REGRESSION_PREDICTORS)})["id"] == "RQ13"
    assert sc.match_research_question("reg", {"outcome": "Log_Votes", "predictors": ["Format"]}) is None
```

- [ ] **Step 2: Run the tests to verify they fail**

Run: `python -m pytest tests -q -k "holm or research or match_research"`
Expected: FAIL (`holm_adjust` missing; `test_research_questions` sees 4 rows)

- [ ] **Step 3: Implement the registry and functions in `stats_core.py`**

- `holm_adjust`: sort ascending; adjusted_i = max over j ≤ i of min(1, (m − j)·p_j) in sorted order; return in the original order.
- `answer_research_questions`:
  - Runs each RQ by `kind`. A missing column or `ValueError` gives result "Not testable with the current data", with `p` and Holm left as NaN.
  - The headline p for `reg` is the overall F p.
  - `Survives Holm?` is "Yes"/"No" from `holm_adjust` over the testable p-values only.
  - `Selections` reads e.g. "Grouping: Format · Numeric: IMDb_Score".
- `match_research_question` returns `None` unless `subset == "All titles"`. Regression predictors match as a set.

- [ ] **Step 4: Run the tests to verify they pass**

Run: `python -m pytest tests -q`
Expected: all tests pass.

- [ ] **Step 5: Commit**

```bash
git add stats_core.py tests/test_stats_core.py
git commit -m "feat: 13 research questions in four business themes with Holm correction"
```

---

### Task 3: Bottom lines, Learn-more split and regression meaning (text guard)

**Files:**
- Create: `tests/fixtures/interpretation_snapshot.json`
- Modify: `stats_core.py` (`interpret_t_test`, `interpret_anova`, `interpret_chi_square`, `interpret_regression`; add `regression_hypotheses`, `GLOSSARY`)
- Test: `tests/test_stats_core.py`

**Interfaces:**
- Consumes: `plain_answer(kind, r)` (Task 2).
- Produces:
  - `interpret_t_test(r, df=None)`, `interpret_anova(r, tukey=None, df=None)`, `interpret_chi_square(r, df=None)` and `interpret_regression(r)` each return `{"bottom": str, "means": str, "proposition": str, "learn_more": str}`. `learn_more` may be `""`.
  - `regression_hypotheses(r: dict) -> dict`, same keys as `t_test_hypotheses` (`h0_tex`, `ha_tex`, `h0`, `ha`, `note`).
  - `GLOSSARY: dict[str, str]`, keys exactly: "H0 / Ha", "α (significance level)", "p-value", "Confidence interval", "Effect size (Cohen's d, η², Cramér's V)", "Welch's t-test", "Tukey HSD", "Central Limit Theorem", "Skewness", "Kurtosis".

Text moved into `learn_more`, verbatim:
- ANOVA: the "**Why ANOVA instead of multiple t-tests?** …" paragraph.
- t-test and ANOVA: the `_skew_note` text.
- Regression: the "**Why this matters:** …" paragraph.

Everything else stays in `means`/`proposition` unchanged. Regression `means` = the current head plus the "Effects that survive adjustment" body. Regression `proposition` = the current "**Netflix takeaway:** …" sentence.

- [ ] **Step 1: Generate the snapshot from the current code (before any edit in this task)**

Write `tests/fixtures/interpretation_snapshot.json`: a list of `{"case": str, "means": str, "proposition": str}`. Cover:
- t-test for every `T_TEST_GROUPS` × `TEST_VALUE_COLS` on "All titles";
- ANOVA for every `TEST_VALUE_COLS` on "All titles" (with Tukey when p < α);
- chi-square for every `CHI_ROW_COLS` × `CHI_COL_COLS` pair with row ≠ col;
- regression for every `TEST_VALUE_COLS` with all predictors. Store `means` as the full current string and `proposition` as "".

Build it with a short one-off script run from the repository root. Do not commit the script.

- [ ] **Step 2: Write the failing tests**

```python
SNAP = json.loads((Path(__file__).parent / "fixtures" / "interpretation_snapshot.json").read_text(encoding="utf-8"))

def _current(case, demo):  # rebuilds the case from its name: "t|Origin|IMDb_Score", "anova||Log_Votes", "chi|Format|Origin", "reg||Duration"
    ...

@pytest.mark.parametrize("snap", SNAP, ids=[s["case"] for s in SNAP])
def test_meaning_unchanged(snap, demo):
    out = _current(snap["case"], demo)
    assert set(out) == {"bottom", "means", "proposition", "learn_more"}
    assert out["bottom"].startswith(("Yes:", "No:"))
    old_text = snap["means"] + snap["proposition"]
    new_text = out["means"] + out["proposition"] + out["learn_more"]
    norm = lambda s: " ".join(s.split())
    for sentence in re.split(r"(?<=[.!?])\s+", norm(old_text)):
        assert sentence in norm(new_text)

def test_regression_hypotheses(demo):
    h = sc.regression_hypotheses(sc.ols_regression(demo, "IMDb_Score", sc.REGRESSION_PREDICTORS))
    assert r"\beta" in h["h0_tex"] and "= 0" in h["h0_tex"]

def test_glossary_keys():
    assert len(sc.GLOSSARY) == 10 and all(v.endswith(".") for v in sc.GLOSSARY.values())
```

`_current` dispatches on the first field of `case` and calls the matching `interpret_*`. It runs Tukey for ANOVA when p < α, exactly as in Step 1. Add `import json, re` at the top of the test file.

- [ ] **Step 3: Run the tests to verify they fail**

Run: `python -m pytest tests -q -k "meaning_unchanged or regression_hypotheses or glossary"`
Expected: FAIL (`KeyError: 'bottom'` / missing attributes)

- [ ] **Step 4: Implement**

- Each `interpret_*` adds `"bottom": plain_answer(kind, r)` and moves the listed paragraphs into `"learn_more"`.
- `regression_hypotheses`:
  - `h0_tex` = `H_0:\ \beta_1 = \beta_2 = \dots = \beta_k = 0`;
  - `ha_tex` = `H_a:\ \text{at least one } \beta_j \neq 0`;
  - `note` = `f"β = effect of each dummy term vs. its reference level · overall F-test · α = {ALPHA}"`.
- Write one plain sentence ending in "." per `GLOSSARY` entry.

- [ ] **Step 5: Run the tests to verify they pass**

Run: `python -m pytest tests -q`
Expected: all tests pass. If `test_research_questions` or `test_p_value_wording` reference the old string return of `interpret_regression`, update them to use `["means"]`.

- [ ] **Step 6: Commit**

```bash
git add stats_core.py tests/test_stats_core.py tests/fixtures/interpretation_snapshot.json
git commit -m "feat: bottom-line sentences, learn-more notes and glossary; guard interpretation text"
```

---

### Task 4: Five-step layout on the four test pages

**Files:**
- Modify: `app.py` (tabs 4–7 plus new helpers)
- Create: `tests/test_app_smoke.py`

**Interfaces:**
- Consumes:
  - `match_research_question`, `t_test_assumptions`, `anova_assumptions`, `chi_square_assumptions` and `regression_assumptions` (Tasks 1–2);
  - the `interpret_*` dicts and `regression_hypotheses` (Task 3);
  - the existing `t_test_hypotheses`, `anova_hypotheses` and `chi_square_hypotheses`.
- Produces, as `app.py` helpers:
  - `step_header(n: int, title: str)`: renders "① Question" … "⑤ Meaning" as `####`.
  - `question_box(slot, kind: str, params: dict, subset: str, fallback: str)`.
  - `assumptions_box(out: dict, plots: str)`, with `plots` in `{"qq", "qq+resid"}`.
  - `meaning_box(out: dict, decision: str)`, which replaces `proposition_box`.

Page order on each test tab, top to bottom. On-screen order must match the numbers:
1. **① Question**: full width. Use a slot reserved at the top with `st.container()`, filled after the widgets are read (the same pattern the current `hypotheses_box` uses).
2. **② Hypotheses**: full width, the existing `hypotheses_box`.
3. Two columns `[1, 3]`: the parameter card on the left; **③ Assumptions** on the right.
4. **④ Result**: full width. The existing monospace output and chart (plus Tukey on ANOVA, coefficient plot on regression), unchanged.
5. **⑤ Meaning**: full width.

Rendering rules:
- **Question box:**
  - match: `f"This page answers **{rq['id']}** — {rq['question']}"` plus `st.caption(rq["why"])`;
  - no match: the `fallback` sentence, e.g. `f"Exploring: does {value} differ by {group}?"` (t-test/ANOVA), `f"Exploring: are {row} and {col} related?"` (chi-square), `f"Exploring: what drives {outcome}?"` (regression).
- **Assumptions box:**
  - one row per check: icon ✅ (`"ok"`), ⚠️ (`"warn"`), ℹ️ (`"info"`) · bold name · detail;
  - if `out.get("welch")`, show `f"Welch's ANOVA (robust to unequal variances): F = {F:.3f}, df = {df1:.0f}, {df2:.1f}, p = {p:.4g}"` and whether it agrees with the F-test decision;
  - expander "Show diagnostic plots": a normal Q-Q plot per entry in `out["qq"]` from `stats.probplot`, and for regression also residuals vs fitted.
- **Meaning box** (`st.container(border=True)`, title "Business Proposition & What This Data Means"):
  - decision badge: green background `#E6F4EA` with text "Reject H0: evidence of a difference/association" when `decision == "Reject H0"`, else grey `#F0F2F5` with "Fail to reject H0: no evidence of a difference/association";
  - then `**Bottom line:** {bottom}`, "What This Data Means", "Actionable Business Proposition for Netflix";
  - then `st.expander("Learn more")` with `learn_more`, only when it is non-empty.
- **Regression tab:** gains ① Question, ② Hypotheses (`regression_hypotheses`), ③ Assumptions and ⑤ Meaning. It keeps its coefficient plot under ④.
- If the test raised (`r is None`): render ① and ② only; skip ③ and ⑤.

- [ ] **Step 1: Write the failing smoke tests**

```python
from pathlib import Path
import pytest
from streamlit.testing.v1 import AppTest

APP = str(Path(__file__).resolve().parents[1] / "app.py")
pytestmark = pytest.mark.skipif(not (Path(APP).parent / "data" / "STA TP.xlsx").exists(), reason="data missing")

@pytest.fixture(scope="module")
def at():
    a = AppTest.from_file(APP, default_timeout=120); a.run(); return a

def _md(a): return " ".join(m.value for m in a.markdown)

def test_app_runs_and_has_five_steps(at):
    assert not at.exception and not at.error
    md = _md(at)
    for h in ["① Question", "② Hypotheses", "③ Assumptions", "④ Result", "⑤ Meaning"]:
        assert md.count(h) == 4  # four test pages
    assert "This page answers **RQ2**" in md   # t-test default: Origin × IMDb_Score
    assert "Bottom line:" in md

def test_app_chi_same_variable_has_no_meaning_box(at):
    at.selectbox(key="cs_row").set_value("Format"); at.selectbox(key="cs_col").set_value("Format"); at.run()
    assert not at.exception
    assert _md(at).count("⑤ Meaning") == 3
```

- [ ] **Step 2: Run to verify they fail**

Run: `python -m pytest tests/test_app_smoke.py -q`
Expected: FAIL (`assert 0 == 4`)

- [ ] **Step 3: Implement the helpers and rewire tabs 4–7 in `app.py`**

Remove `proposition_box` and `interpretation` once nothing calls them. Keep `ci_chart`, `group_boxplot` and `run_or_warn`.

- [ ] **Step 4: Run all tests and the full widget sweep**

Run: `python -m pytest tests -q`
Expected: all tests pass.

Then run every selectbox/radio combination through AppTest (same sweep as the previous release: all options of `vt_var`, `mo_var`, `tt_group`×`tt_value`×`tt_subset`, `an_value`×`an_subset`, `cs_row`×`cs_col`, `rg_outcome`).
Expected: 80 combinations, no `exception` or `error` elements.

- [ ] **Step 5: Commit**

```bash
git add app.py tests/test_app_smoke.py
git commit -m "feat: five-step Question-Hypotheses-Assumptions-Result-Meaning layout on test pages"
```

---

### Task 5: Overview restructure, glossary and page captions

**Files:**
- Modify: `app.py` (Overview tab, Variable Types and Moments tabs)
- Test: `tests/test_app_smoke.py`

**Interfaces:**
- Consumes: `answer_research_questions`, `RQ_THEMES`, `RQ_METHOD_NOTE` (Task 2); `GLOSSARY` (Task 3).
- Produces: no new functions.

Overview order:
1. Title + caption + "Final sample size" line (existing).
2. "How to read this app" card, 3 bullets (exact copy):
   - "Pick a tab at the top; each test page reads top to bottom: ① Question → ② Hypotheses → ③ Assumptions → ④ Result → ⑤ Meaning."
   - "A green badge means the result is statistically significant at α = 0.05; grey means no evidence of a difference."
   - "The research questions below say which tab and selections answer each one."
3. "Research Questions": `st.caption(RQ_METHOD_NOTE)`, then one `st.expander(f"{theme}: {purpose}", expanded=True)` per theme. Each holds an `st.dataframe` of that theme's rows with columns `#`, `Question`, `Why it matters`, `Tab`, `Selections`, `Answer`, `Result (α = 0.05)`, `Survives Holm?`.
4. Analytical workflow + metrics + column summary (existing).
5. Data Quality & Sampling (existing).
6. `st.expander("Glossary")`: one `**term**: definition` line per `GLOSSARY` item.
7. Data preview (existing).

Captions (exact copy):
- Variable Types top: "What this page shows: whether each variable is numeric or categorical, and the summary that fits its type."
- Moments & Distribution top: "What this page shows: the centre, spread, asymmetry and tail weight of a numeric variable, and what they mean in practice."

- [ ] **Step 1: Write the failing test**

```python
def test_overview_guides_the_reader(at):
    md = _md(at)
    assert "How to read this app" in md and "Glossary" in [e.label for e in at.expander]
    labels = [e.label for e in at.expander]
    for theme in ["Quality", "Audience demand", "Portfolio mix", "Drivers together"]:
        assert any(l.startswith(theme) for l in labels)
    assert any("What this page shows" in c.value for c in at.caption)
```

- [ ] **Step 2: Run to verify it fails**

Run: `python -m pytest tests/test_app_smoke.py -q -k overview`
Expected: FAIL (`"How to read this app"` not found)

- [ ] **Step 3: Implement the Overview order and the captions in `app.py`**

Keep the cached `research_questions(data)` wrapper. It now returns the 13-row table.

- [ ] **Step 4: Run all tests**

Run: `python -m pytest tests -q`
Expected: all tests pass.

- [ ] **Step 5: Commit**

```bash
git add app.py tests/test_app_smoke.py
git commit -m "feat: guided Overview with themed research questions and glossary"
```

---

### Task 6: Project spec update and final verification

**Files:**
- Modify: `CLAUDE.md`

**Interfaces:**
- Consumes: everything above.
- Produces: no code.

Changes to `CLAUDE.md`:
- Replace the Tab 1 **Research Questions** bullet with: the 13 questions in 4 themes (one line each, as in the Task 2 table), `RQ_METHOD_NOTE`, the Holm column, the "How to read this app" card and the Glossary.
- Replace the "Standard Test-Page Layout" section with the ①–⑤ order from Task 4, including:
  - the decision badge;
  - "Bottom line";
  - "Learn more";
  - that the regression tab follows the same order.
- Add an "Assumption Checks" section listing the checks per test and the verdict rules from Task 1 (normality: ok / CLT-ok / warn; Levene; Welch ANOVA fallback; E_ij ≥ 5; Breusch-Pagan; VIF < 5).
- Add `tests/test_app_smoke.py` to the Code Layout section.

- [ ] **Step 1: Edit `CLAUDE.md` as listed**

- [ ] **Step 2: Verify**

Run: `python -m pytest tests -q`
Expected: all tests pass.

Run: `streamlit run app.py --server.headless true --server.port 8599`, then `curl -s http://localhost:8599/_stcore/health`
Expected: `ok`. Stop the server afterwards.

Re-read `CLAUDE.md` and the in-app copy, and confirm both follow the Global Constraints' neutral-wording rule.

- [ ] **Step 3: Commit**

```bash
git add CLAUDE.md
git commit -m "docs: describe research questions, five-step pages and assumption checks"
```
