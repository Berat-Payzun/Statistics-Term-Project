import datetime as dt
import io
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import stats_core as sc  # noqa: E402

DATA_PATH = sc.DATA_DIR / sc.DATA_FILE
pytestmark = pytest.mark.skipif(not DATA_PATH.exists(), reason=f"data/{sc.DATA_FILE} not present")


@pytest.fixture(scope="module")
def demo():
    """The team's real dataset (fixture name kept short for the existing tests)."""
    return sc.resolve_data()[0]


def test_real_data_schema(demo):
    assert len(demo) == 300 and demo["Title"].is_unique
    assert list(demo.columns) == sc.ALL_COLS
    for col, levels in sc.LEVEL_ORDER.items():
        assert set(demo[col]) == set(levels)
    assert (demo["Release_Era"] == np.where(demo["Release_Year"] < 2018, "Legacy_Pre_2018",
                                            "Modern_2018_Plus")).all()
    assert {"23:59", "02:22"} <= set(demo["Title"])  # Excel times shown as typed


def test_cleaning_rules():
    raw = pd.DataFrame({
        "Title": [" A ", "A", None, "B", dt.time(23, 59)],
        "Format": ["Movie ", "Movie", "Movie", " TV Show", "Movie"],
        "Origin": ["US", "US", "US", "International ", "US"],
        "IMDb_Score": ["7,5", "6,1", "5.0", 8, 6],
        "Release_Year": [2010, 2015, 2020, 2021, 2017],
        "Votes_per_ Year": [1.0, 2.0, 3.0, 4.0, 5.0],
    })
    report = {}
    out = sc.clean_data(raw, report)
    assert list(out["Title"]) == ["A", "B", "23:59"]
    assert "Votes_Per_Year" in out.columns and "Votes_per_ Year" not in out.columns
    assert report["renamed"] == {"Votes_per_ Year": "Votes_Per_Year"}
    assert out["Format"].tolist() == ["Movie", "TV Show", "Movie"]
    assert out["IMDb_Score"].tolist() == [7.5, 8.0, 6.0]
    assert out["Release_Era"].tolist() == ["Legacy_Pre_2018", "Modern_2018_Plus", "Legacy_Pre_2018"]
    assert (report["blank_titles"], report["duplicates"], report["rows_out"]) == (1, 1, 3)
    assert report["stripped"] >= 4
    assert "Rows analysed (n)" in sc.cleaning_log("test", report)


def test_load_reads_sayfa1_only(demo):
    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as xw:
        demo.iloc[:50].to_excel(xw, sheet_name="Sayfa1", index=False)
        demo.iloc[50:].to_excel(xw, sheet_name="Other", index=False)
    buf.seek(0)
    report = {}
    assert len(sc.load_data(buf, report)) == 50
    assert report["sheets"] == {"Sayfa1": 50}


def test_missing_file_raises(tmp_path):
    with pytest.raises(FileNotFoundError, match="STA TP.xlsx"):
        sc.resolve_data(tmp_path)
    assert not hasattr(sc, "make_fallback_data")


def test_moments_match_scipy(demo):
    m = sc.moments(demo["IMDb_Votes"])
    assert abs(sc.moments(demo["Log_Votes"])["skew"]) < abs(m["skew"])  # log compresses outliers
    assert m["skew"] == pytest.approx(stats.skew(demo["IMDb_Votes"]))
    assert m["kurt"] == pytest.approx(stats.kurtosis(demo["IMDb_Votes"], fisher=True))
    assert m["skew"] > 1  # lognormal votes are right-skewed
    assert "right-skewed" in sc.interpret_moments(m, "IMDb_Votes")


def test_welch(demo):
    r = sc.welch_t_test(demo, "Format", "Duration")
    a = demo.loc[demo.Format == "Movie", "Duration"]
    b = demo.loc[demo.Format == "TV Show", "Duration"]
    ref = stats.ttest_ind(a, b, equal_var=False)
    assert r["t"] == pytest.approx(ref.statistic)
    assert r["p"] == pytest.approx(ref.pvalue)
    ci = ref.confidence_interval(0.95)
    assert r["ci"] == pytest.approx((ci.low, ci.high))
    assert r["decision"] == "Reject H0"


def test_anova(demo):
    r = sc.one_way_anova(demo, "Target_Age_Tier", "IMDb_Score")
    groups = [demo.loc[demo.Target_Age_Tier == g, "IMDb_Score"] for g in ["Family", "Teen", "Mature"]]
    assert r["F"] == pytest.approx(stats.f_oneway(*groups).statistic)
    sst = ((demo.IMDb_Score - demo.IMDb_Score.mean()) ** 2).sum()
    assert r["ssb"] + r["ssw"] == pytest.approx(sst)
    assert r["F"] == pytest.approx(r["msb"] / r["msw"])
    assert list(r["summary"].index) == ["Family", "Teen", "Mature"]


def test_chi_square(demo):
    r = sc.chi_square(demo, "Format", "Target_Age_Tier")
    ref = stats.chi2_contingency(pd.crosstab(demo.Format, demo.Target_Age_Tier), correction=False)
    assert r["chi2"] == pytest.approx(ref.statistic)
    assert r["df"] == 2
    assert r["valid"] == (r["min_expected"] >= 5)
    assert np.isclose(r["expected"].to_numpy().sum(), 300)
    with pytest.raises(ValueError):
        sc.chi_square(demo, "Format", "Format")


def test_subset_by_format(demo):
    assert len(sc.subset_by_format(demo, "All titles")) == 300
    movies = sc.subset_by_format(demo, "Movies only")
    tv = sc.subset_by_format(demo, "TV Shows only")
    assert set(movies.Format) == {"Movie"} and set(tv.Format) == {"TV Show"}
    assert len(movies) + len(tv) == 300
    r = sc.one_way_anova(movies, "Target_Age_Tier", "Duration")
    assert r["summary"]["n"].sum() == len(movies)


def test_duration_caveat():
    assert "not comparable" in sc.duration_caveat("Duration", "Format", "All titles")
    assert "Content Subset" in sc.duration_caveat("Duration", "Target_Age_Tier", "All titles")
    assert sc.duration_caveat("Duration", "Origin", "Movies only") == ""
    assert sc.duration_caveat("IMDb_Score", "Origin", "All titles") == ""


def test_tukey_matches_scipy(demo):
    t = sc.tukey_hsd(demo, "Target_Age_Tier", "IMDb_Score")["table"]
    groups = {g: demo.loc[demo.Target_Age_Tier == g, "IMDb_Score"] for g in ["Family", "Teen", "Mature"]}
    ref = stats.tukey_hsd(*groups.values())
    row = t.set_index("Comparison").loc["Mature-Family"]
    assert row["diff"] == pytest.approx(groups["Mature"].mean() - groups["Family"].mean())
    assert row["p adj"] == pytest.approx(ref.pvalue[2, 0])
    assert row["lwr"] < row["diff"] < row["upr"]
    assert list(t["Comparison"]) == ["Teen-Family", "Mature-Family", "Mature-Teen"]


def test_anova_interpretation_uses_tukey(demo):
    r = sc.one_way_anova(demo, "Target_Age_Tier", "IMDb_Score")
    r["p"] = 0.001  # force the significant branch regardless of the data
    out = sc.interpret_anova(r, sc.tukey_hsd(demo, "Target_Age_Tier", "IMDb_Score"), demo)
    assert "Tukey HSD post-hoc" in out["means"] and "Mature-Family" in out["means"]
    assert out["proposition"]


def test_regression_single_predictor_equals_pooled_t(demo):
    r = sc.ols_regression(demo, "IMDb_Score", ["Origin"])
    a = demo.loc[demo.Origin == "US", "IMDb_Score"]
    b = demo.loc[demo.Origin == "International", "IMDb_Score"]
    ref = stats.ttest_ind(b, a, equal_var=True)
    row = r["coef"].loc["OriginInternational"]
    assert row["Estimate"] == pytest.approx(b.mean() - a.mean())
    assert r["coef"].loc["(Intercept)", "Estimate"] == pytest.approx(a.mean())
    assert row["t value"] == pytest.approx(ref.statistic)
    assert row["Pr(>|t|)"] == pytest.approx(ref.pvalue)
    assert r["p"] == pytest.approx(ref.pvalue)  # overall F equals t^2 with one dummy


def test_regression_full_model(demo):
    r = sc.ols_regression(demo, "IMDb_Score", sc.REGRESSION_PREDICTORS)
    assert len(r["coef"]) == 6 and r["df_resid"] == 300 - 6
    assert 0 <= r["adj_r2"] <= r["r2"] <= 1
    assert r["refs"]["Target_Age_Tier"] == "Family"
    assert "holding the other variables constant" in sc.interpret_regression(r)["means"].lower()
    with pytest.raises(ValueError):
        sc.ols_regression(demo, "IMDb_Score", [])
    with pytest.raises(ValueError):
        sc.ols_regression(demo.iloc[:3], "IMDb_Score", sc.REGRESSION_PREDICTORS)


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


def test_p_value_wording(demo):
    assert sc._p_text(1e-20) == "p < 2.2e-16"
    assert sc._p_text(0.01234, "p-value") == "p-value = 0.01234"
    assert sc._p_vs_alpha(1e-20) == "p < 2.2e-16"
    assert sc._p_vs_alpha(0.01) == "p = 0.01 < 0.05"
    assert sc._p_vs_alpha(0.3) == "p = 0.3 ≥ 0.05"
    r = sc.welch_t_test(demo, "Format", "Duration")  # p is far below 2.2e-16
    reg = sc.ols_regression(demo, "Duration", sc.REGRESSION_PREDICTORS)
    texts = [r["text"], sc.interpret_t_test(r)["means"], reg["text"], sc.interpret_regression(reg)["means"],
             sc.answer_research_questions(demo).to_string()]
    assert not any("= <" in t for t in texts)
    assert "p-value < 2.2e-16" in r["text"] and "p < 2.2e-16" in sc.interpret_t_test(r)["means"]


def test_hypotheses_follow_selection():
    h = sc.t_test_hypotheses("Origin", "IMDb_Score", ["US", "International"])
    assert r"\mu_{\text{US}} = \mu_{\text{International}}" in h["h0_tex"] and r"\neq" in h["ha_tex"]
    h = sc.anova_hypotheses("Target_Age_Tier", "Log_Votes", ["Family", "Teen", "Mature"])
    assert h["h0_tex"].count("=") == 2 and "Log_Votes" in h["note"]
    h = sc.chi_square_hypotheses("Release_Era", "Origin")
    assert r"Release\_Era" in h["h0_tex"] and "independent" in h["h0"]


@pytest.mark.parametrize("value", sc.TEST_VALUE_COLS)
def test_every_test_page_has_a_proposition(demo, value):
    for sub in sc.FORMAT_SUBSETS:
        d = sc.subset_by_format(demo, sub)
        for g in sc.T_TEST_GROUPS:
            if sub != "All titles" and g == "Format":
                continue
            out = sc.interpret_t_test(sc.welch_t_test(d, g, value), d)
            assert out["means"].startswith(("**Reject H0**", "**Fail to Reject H0**")) and out["proposition"]
        r = sc.one_way_anova(d, "Target_Age_Tier", value)
        tk = sc.tukey_hsd(d, "Target_Age_Tier", value) if r["p"] < sc.ALPHA else None
        assert sc.interpret_anova(r, tk, d)["proposition"]


def test_chi_square_propositions(demo):
    for row in sc.CHI_ROW_COLS:
        for col in sc.CHI_COL_COLS:
            if row != col:
                out = sc.interpret_chi_square(sc.chi_square(demo, row, col), demo)
                assert out["means"] and out["proposition"]


def test_takeaways(demo):
    assert "compresses extreme viral outliers" in sc.variable_takeaways(demo, "Log_Votes")
    assert "Taking logs cuts skewness" in sc.moments_takeaways(demo, "IMDb_Votes", sc.moments(demo["IMDb_Votes"]))
    for var in sc.ANALYSIS_COLS:
        assert sc.variable_takeaways(demo, var)


# ------------------------------------------------------------ assumption checks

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
    w = np.array([x.size / x.var(ddof=1) for x in g])
    m = np.array([x.mean() for x in g])
    mw = (w * m).sum() / w.sum()
    k = 3
    lam = (((1 - w / w.sum()) ** 2) / np.array([x.size - 1 for x in g])).sum()
    F = ((w * (m - mw) ** 2).sum() / (k - 1)) / (1 + 2 * (k - 2) / (k ** 2 - 1) * lam)
    r = sc.welch_anova(df, "G", "V")
    assert r["F"] == pytest.approx(F) and r["df1"] == 2 and r["df2"] == pytest.approx((k ** 2 - 1) / (3 * lam))


def test_anova_assumptions_real(demo):
    out = sc.anova_assumptions(demo, "Target_Age_Tier", "IMDb_Score")
    assert [c["name"] for c in out["checks"]] == ["Independence", "Normality (residuals)", "Equal variances",
                                                  "Group sizes"]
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
    assert list(out["vif"].index) == sc.REGRESSION_PREDICTORS and (out["vif"] >= 1).all()
    assert np.allclose(r["fitted"] + r["resid"], r["y"])


# ------------------------------------------------- interpretation text guard

SNAP = json.loads((Path(__file__).parent / "fixtures" / "interpretation_snapshot.json").read_text(encoding="utf-8"))


def _current(case, demo):
    kind, a, b = case.split("|")
    if kind == "t":
        return sc.interpret_t_test(sc.welch_t_test(demo, a, b), demo)
    if kind == "anova":
        r = sc.one_way_anova(demo, "Target_Age_Tier", b)
        tk = sc.tukey_hsd(demo, "Target_Age_Tier", b) if r["p"] < sc.ALPHA else None
        return sc.interpret_anova(r, tk, demo)
    if kind == "chi":
        return sc.interpret_chi_square(sc.chi_square(demo, a, b), demo)
    return sc.interpret_regression(sc.ols_regression(demo, b, sc.REGRESSION_PREDICTORS))


@pytest.mark.parametrize("snap", SNAP, ids=[s["case"] for s in SNAP])
def test_meaning_unchanged(snap, demo):
    out = _current(snap["case"], demo)
    assert set(out) == {"bottom", "means", "proposition", "learn_more"}
    assert out["bottom"].startswith(("Yes:", "No:"))
    old_text = snap["means"] + " " + snap["proposition"]
    new_text = out["means"] + " " + out["proposition"] + " " + out["learn_more"]

    def norm(s):
        return " ".join(s.split())
    for sentence in re.split(r"(?<=[.!?])\s+", norm(old_text)):
        assert sentence in norm(new_text)


def test_regression_hypotheses(demo):
    h = sc.regression_hypotheses(sc.ols_regression(demo, "IMDb_Score", sc.REGRESSION_PREDICTORS))
    assert r"\beta" in h["h0_tex"] and "= 0" in h["h0_tex"]


def test_glossary_keys():
    assert len(sc.GLOSSARY) == 10 and all(v.endswith(".") for v in sc.GLOSSARY.values())


# ------------------------------------------------------------ final-review fixes

def test_anova_constant_group_has_no_welch_nan():
    df = pd.DataFrame({"G": ["Family"] * 5 + ["Teen"] * 6 + ["Mature"] * 6,
                       "V": [5.0] * 5 + [1, 9, 2, 8, 3, 7] + [4, 6, 5, 4, 6, 5]})
    out = sc.anova_assumptions(df, "G", "V")
    ev = next(c for c in out["checks"] if c["name"] == "Equal variances")
    assert ev["status"] == "info" and out["welch"] is None
    assert not any(t in c["detail"] for c in out["checks"] for t in ("nan", "inf"))


def test_vif_single_multilevel_predictor(demo):
    out = sc.regression_assumptions(sc.ols_regression(demo, "IMDb_Score", ["Target_Age_Tier"]))
    assert np.allclose(out["vif"], 1.0)


def test_normality_warn_needs_same_small_group():
    # the group that fails Shapiro has n >= 30; the small group passes -> CLT-ok, not warn
    assert sc.normality_check([0.001, 0.5], [40, 20], [0.1, 0.1], "x", ["A", "B"])["status"] == "ok"


def test_anova_normality_detail_names_pooled_residuals(demo):
    norm = sc.anova_assumptions(demo, "Target_Age_Tier", "IMDb_Score")["checks"][1]
    assert "pooled residuals" in norm["detail"] and "n = 300" in norm["detail"]


def test_null_wording_is_no_evidence(demo):
    r = sc.ols_regression(demo, "Duration", ["Origin"])
    r["p"] = 0.5  # force the non-significant branch
    assert sc.plain_answer("reg", r).startswith("No: no evidence that")
    h = sc.regression_hypotheses({"outcome": "IMDb_Score"})
    assert "associated" in h["h0"] and "changes" not in h["h0"]
