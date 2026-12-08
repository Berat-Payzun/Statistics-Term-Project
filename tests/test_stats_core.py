import io
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import stats_core as sc  # noqa: E402


@pytest.fixture(scope="module")
def demo():
    return sc.make_fallback_data()


def test_fallback_shape_and_determinism(demo):
    assert demo.shape == (300, 9)
    assert list(demo.columns) == sc.ALL_COLS
    pd.testing.assert_frame_equal(demo, sc.make_fallback_data())
    for col, levels in sc.LEVEL_ORDER.items():
        assert set(demo[col]) == set(levels)


def test_cleaning_rules():
    raw = pd.DataFrame({
        "Title": ["10 000 timmar", "A", "A", None, "B"],
        "Format": ["Movie"] * 5,
        "IMDb_Score": ["7,5", "6,1", "6,1", "5.0", 8],
        "Release_Year": [2010, 2015, 2015, 2020, 2021],
        "Runtime_Mins": [90, 100, 100, 45, 50],
    })
    out = sc.clean_data(raw)
    assert "Runtime_Mins" not in out.columns and out["Duration"].tolist() == [100, 50]
    assert list(out["Title"]) == ["A", "B"]
    assert out["IMDb_Score"].tolist() == [6.1, 8.0]
    assert out["Release_Era"].tolist() == ["Legacy_Pre_2018", "Modern_2018_Plus"]


def test_xlsx_multi_sheet_concat(demo):
    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as xw:
        demo.iloc[:100].to_excel(xw, sheet_name="Member1", index=False)
        demo.iloc[100:].to_excel(xw, sheet_name="Member2", index=False)
    buf.seek(0)
    out = sc.load_data(buf, "team.xlsx")
    assert len(out) == 300


def test_moments_match_scipy(demo):
    m = sc.moments(demo["IMDb_Votes"])
    assert m["skew"] == pytest.approx(stats.skew(demo["IMDb_Votes"]))
    assert m["kurt"] == pytest.approx(stats.kurtosis(demo["IMDb_Votes"], fisher=True))
    assert m["skew"] > 1  # lognormal votes are right-skewed
    assert "right-skewed" in sc.interpret_moments(m, "IMDb_Votes")


def test_welch(demo):
    r = sc.welch_t_test(demo, "Format", "Duration")
    a = demo.loc[demo.Format == "Movie", "Duration"]
    b = demo.loc[demo.Format == "TV_Show", "Duration"]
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
    assert r["valid"]
    assert np.isclose(r["expected"].to_numpy().sum(), 300)
    with pytest.raises(ValueError):
        sc.chi_square(demo, "Format", "Format")


def test_resolve_falls_back(tmp_path):
    df, label, report = sc.resolve_data(tmp_path)
    assert len(df) == 300 and "Demo" in label and report["simulated"]


def test_subset_by_format(demo):
    assert len(sc.subset_by_format(demo, "All titles")) == 300
    movies = sc.subset_by_format(demo, "Movies only")
    tv = sc.subset_by_format(demo, "TV Shows only")
    assert set(movies.Format) == {"Movie"} and set(tv.Format) == {"TV_Show"}
    assert len(movies) + len(tv) == 300
    r = sc.one_way_anova(movies, "Target_Age_Tier", "Duration")
    assert r["summary"]["n"].sum() == len(movies)


def test_duration_caveat():
    assert "not comparable" in sc.duration_caveat("Duration", "Format", "All titles")
    assert "Content Subset" in sc.duration_caveat("Duration", "Target_Age_Tier", "All titles")
    assert sc.duration_caveat("Duration", "Origin", "Movies only") == ""
    assert sc.duration_caveat("IMDb_Score", "Origin", "All titles") == ""


def test_cleaning_report():
    raw = pd.DataFrame({
        "Title": ["10 000 timmar", "A", "A", None, "B", ""],
        "IMDb_Score": ["7,5", "6,1", "6,1", "5.0", "n/a", 7],
        "Duration": [90, 100, 100, 45, "90 min", 50],
    })
    report = {}
    out = sc.clean_data(raw, report)
    assert report["rows_in"] == 6 and report["rows_out"] == len(out) == 2
    assert (report["blank_titles"], report["template_rows"], report["duplicates"]) == (2, 1, 1)
    assert report["unreadable"] == {"IMDb_Score": 1, "Duration": 1}
    assert "Rows analysed (n)" in sc.cleaning_log("test", report)


def test_load_report_counts_sheets(demo):
    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as xw:
        demo.iloc[:100].to_excel(xw, sheet_name="Member1", index=False)
        demo.iloc[100:].to_excel(xw, sheet_name="Member2", index=False)
    buf.seek(0)
    report = {}
    sc.load_data(buf, "team.xlsx", report)
    assert report["sheets"] == {"Member1": 100, "Member2": 200}


def test_resolve_prefers_xlsx_then_csv(tmp_path, demo):
    demo.iloc[:50].to_csv(tmp_path / "netflix_clean.csv", index=False)
    df, label, report = sc.resolve_data(tmp_path)
    assert len(df) == 50 and "netflix_clean.csv" in label and not report["simulated"]
    demo.iloc[:80].to_excel(tmp_path / "netflix_content_strategy_data.xlsx", index=False)
    df, label, _ = sc.resolve_data(tmp_path)
    assert len(df) == 80 and label.endswith(".xlsx")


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
    text = sc.interpret_anova(r, sc.tukey_hsd(demo, "Target_Age_Tier", "IMDb_Score"))
    assert "Tukey HSD post-hoc" in text and "Mature-Family" in text


def test_regression_single_predictor_equals_pooled_t(demo):
    r = sc.ols_regression(demo, "IMDb_Score", ["Origin"])
    a = demo.loc[demo.Origin == "Domestic_US", "IMDb_Score"]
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
    assert "holding the other variables constant" in sc.interpret_regression(r).lower()
    with pytest.raises(ValueError):
        sc.ols_regression(demo, "IMDb_Score", [])
    with pytest.raises(ValueError):
        sc.ols_regression(demo.iloc[:3], "IMDb_Score", sc.REGRESSION_PREDICTORS)


def test_research_questions(demo):
    rq = sc.answer_research_questions(demo)
    assert list(rq["#"]) == ["RQ1", "RQ2", "RQ3", "RQ4"]
    assert not rq["Result (α = 0.05)"].str.contains("Not testable").any()
    missing = sc.answer_research_questions(demo.drop(columns=["Origin"]))
    assert missing.loc[0, "Result (α = 0.05)"].startswith("Not testable")


def test_p_value_wording(demo):
    assert sc._p_text(1e-20) == "p < 2.2e-16"
    assert sc._p_text(0.01234, "p-value") == "p-value = 0.01234"
    assert sc._p_vs_alpha(1e-20) == "p < 2.2e-16"
    assert sc._p_vs_alpha(0.01) == "p = 0.01 < 0.05"
    assert sc._p_vs_alpha(0.3) == "p = 0.3 ≥ 0.05"
    r = sc.welch_t_test(demo, "Format", "Duration")  # p is far below 2.2e-16
    reg = sc.ols_regression(demo, "Duration", sc.REGRESSION_PREDICTORS)
    texts = [r["text"], sc.interpret_t_test(r), reg["text"], sc.interpret_regression(reg),
             sc.answer_research_questions(demo).to_string()]
    assert not any("= <" in t for t in texts)
    assert "p-value < 2.2e-16" in r["text"] and "p < 2.2e-16" in sc.interpret_t_test(r)
