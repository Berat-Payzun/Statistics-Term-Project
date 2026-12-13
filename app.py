"""Interactive Statistics Lab — Streamlit UI. Run with: streamlit run app.py"""

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from scipy import stats

import stats_core as sc

st.set_page_config(page_title="Interactive Statistics Lab", page_icon="📊", layout="wide")

PALETTE = ["#2F5D8A", "#B20710", "#5B8C5A", "#C98B2B"]
MEAN_COLOR, MEDIAN_COLOR = "#C62828", "#1565C0"

st.markdown(
    """
    <style>
      .block-container {padding-top: 2rem; max-width: 1400px;}
      .stTabs [data-baseweb="tab-list"] {gap: 0.25rem; border-bottom: 1px solid #D0D7DE;}
      .stTabs [data-baseweb="tab"] {padding: 0.6rem 1.1rem; font-weight: 600;}
      div[data-testid="stMetricValue"] {font-size: 1.6rem;}
      .card-label {font-size: 0.78rem; text-transform: uppercase; letter-spacing: .06em; color: #57606A;}
      code, pre {font-size: 0.86rem !important;}
    </style>
    """,
    unsafe_allow_html=True,
)


def style_fig(fig: go.Figure, height: int = 400) -> go.Figure:
    fig.update_layout(template="plotly_white", height=height, margin=dict(l=10, r=10, t=50, b=10),
                      font=dict(size=13), legend_title_text="", title_x=0.0)
    fig.update_xaxes(showline=True, linecolor="#D0D7DE")
    fig.update_yaxes(showline=True, linecolor="#D0D7DE", gridcolor="#EEF1F4")
    return fig


def color_map(levels: list[str]) -> dict:
    return {lv: PALETTE[i % len(PALETTE)] for i, lv in enumerate(levels)}


@st.cache_data(show_spinner="Loading data…")
def get_data():
    return sc.resolve_data()


# Tukey HSD costs ~0.4 s (numerical integration); cache it and the RQ table so reruns stay fast.
@st.cache_data(show_spinner=False)
def research_questions(data: pd.DataFrame) -> pd.DataFrame:
    return sc.answer_research_questions(data)


@st.cache_data(show_spinner=False)
def tukey(data: pd.DataFrame, group: str, value: str) -> dict:
    return sc.tukey_hsd(data, group, value)


# ------------------------------------------------------------------ sidebar / data
try:
    df, source, report = get_data()
except FileNotFoundError as exc:
    st.error(f"**Dataset missing.** {exc}", icon="🚫")
    st.stop()
except Exception as exc:  # noqa: BLE001 - show any other load problem instead of a traceback
    st.error(f"**Could not read data/{sc.DATA_FILE}:** {exc}", icon="🚫")
    st.stop()

missing = [c for c in sc.ANALYSIS_COLS if c not in df.columns]
with st.sidebar:
    st.header("Data")
    st.caption(f"Loaded from data/{sc.DATA_FILE} (sheet {sc.DATA_SHEET}). Cleaning trims whitespace, renames "
               "'Votes_per_ Year' to Votes_Per_Year, drops duplicate titles and derives Release_Era.")
    st.success(f"{source}\n\nn = {len(df)} titles")
    if missing:
        st.warning("Missing expected columns: " + ", ".join(missing))
    st.caption(f"Significance level α = {sc.ALPHA}")

tabs = st.tabs(["Overview", "Variable Types", "Moments & Distribution",
                "Two-Sample t-Test", "One-Way ANOVA", "Chi-Square Test", "Multiple Regression"])


def available(cols):
    return [c for c in cols if c in df.columns]


def subset_picker(key: str, group: str) -> str:
    """Content Subset radio, shown only when there is a real choice."""
    options = sc.subset_options(group, df.columns)
    if len(options) == 1:
        return options[0]
    return st.radio("Content Subset", options, key=key, help=sc.SUBSET_HELP)


def run_or_warn(fn, *args):
    """Run a stats_core test; show its ValueError as a warning and return None instead."""
    try:
        return fn(*args)
    except ValueError as exc:
        st.warning(str(exc))
        return None


def histogram(data: pd.DataFrame, var: str, nbins: int, title: str, **trace_kw) -> go.Figure:
    fig = px.histogram(data, x=var, nbins=nbins, color_discrete_sequence=[PALETTE[0]], title=title)
    fig.update_traces(marker_line_color="white", marker_line_width=1, **trace_kw)
    fig.update_yaxes(title="Frequency")
    return fig


def group_boxplot(data: pd.DataFrame, group: str, value: str, levels: list[str], means, subset: str):
    """Boxplot per group level with a black diamond at each group mean."""
    fig = px.box(data.dropna(subset=[group, value]), x=group, y=value, color=group, points="outliers",
                 category_orders={group: levels}, color_discrete_map=color_map(levels),
                 title=f"{value} by {group} · {subset}")
    fig.add_trace(go.Scatter(x=levels, y=list(means), mode="markers", name="Group mean",
                             marker=dict(symbol="diamond", size=11, color="black")))
    st.plotly_chart(style_fig(fig), width="stretch")


def ci_chart(labels, est, lwr, upr, significant, title: str, xtitle: str) -> go.Figure:
    """Horizontal estimate +/- 95% CI chart with a dashed zero line (Tukey pairs, regression terms)."""
    est, lwr, upr = (pd.Series(v, dtype=float).to_numpy() for v in (est, lwr, upr))
    colors = [PALETTE[1] if s else "#8C959F" for s in significant]
    fig = go.Figure(go.Scatter(
        x=est, y=list(labels), mode="markers", marker=dict(size=11, color=colors),
        error_x=dict(type="data", symmetric=False, array=upr - est, arrayminus=est - lwr, thickness=2),
        hovertemplate="%{y}: %{x:.3f}<extra></extra>", showlegend=False))
    fig.add_vline(x=0, line_dash="dash", line_color="#57606A")
    fig.update_layout(title=title, xaxis_title=xtitle, yaxis=dict(autorange="reversed"))
    return style_fig(fig, max(260, 70 * len(labels) + 120))


def interpretation(md: str, title: str = "Interpretation"):
    with st.container(border=True):
        st.markdown(f"#### {title}")
        st.markdown(md)


STEP_ICONS = {1: "①", 2: "②", 3: "③", 4: "④", 5: "⑤"}
STATUS_ICONS = {"ok": "✅", "warn": "⚠️", "info": "ℹ️"}


def step_header(n: int, title: str):
    st.markdown(f"#### {STEP_ICONS[n]} {title}")


def question_box(slot, kind: str, params: dict, subset: str, fallback: str):
    """① Question: the research question these selections answer, or what is being explored."""
    rq = sc.match_research_question(kind, params, subset)
    with slot, st.container(border=True):
        step_header(1, "Question")
        if rq:
            st.markdown(f"This page answers **{rq['id']}** — {rq['question']}")
            st.caption(rq["why"])
        else:
            st.markdown(fallback)
            st.caption("These selections do not match one of the research questions listed on the Overview tab.")


def hypotheses_box(slot, h: dict):
    """② Hypotheses: formal H0 / Ha for the current selections."""
    with slot, st.container(border=True):
        step_header(2, "Hypotheses")
        c0, ca = st.columns(2)
        with c0:
            st.markdown("**Null hypothesis (H₀)**")
            st.latex(h["h0_tex"])
            st.caption(h["h0"])
        with ca:
            st.markdown("**Alternative hypothesis (Hₐ)**")
            st.latex(h["ha_tex"])
            st.caption(h["ha"])
        st.markdown(f"Significance level **α = {sc.ALPHA}** · {h['note']}")


def qq_figure(name: str, values) -> go.Figure:
    (theo, sample), (slope, intercept, _) = stats.probplot(values, dist="norm")
    fig = go.Figure([
        go.Scatter(x=theo, y=sample, mode="markers", marker=dict(size=6, color=PALETTE[0]), name="Titles"),
        go.Scatter(x=theo, y=slope * theo + intercept, mode="lines", line=dict(color=PALETTE[1]),
                   name="Normal reference"),
    ])
    fig.update_layout(title=f"Normal Q-Q plot · {name}", xaxis_title="Theoretical quantiles",
                      yaxis_title="Sample values", showlegend=False)
    return style_fig(fig, 320)


def assumptions_box(slot, out: dict, plots: str = "qq", decision: str | None = None):
    """③ Assumptions: one ✅ / ⚠️ / ℹ️ row per check, plus optional diagnostic plots."""
    with slot, st.container(border=True):
        step_header(3, "Assumptions")
        st.caption("✅ assumption met · ⚠️ read the result with caution · ℹ️ for information")
        for c in out["checks"]:
            st.markdown(f"{STATUS_ICONS[c['status']]} **{c['name']}**: {c['detail']}")
        if w := out.get("welch"):
            agree = (w["p"] < sc.ALPHA) == (decision == "Reject H0")
            st.markdown(f"Welch's ANOVA (robust to unequal variances): F = {w['F']:.3f}, "
                        f"df = {w['df1']:.0f}, {w['df2']:.1f}, p = {w['p']:.4g}. "
                        + ("It agrees with the standard F-test decision." if agree else
                           "It does **not** agree with the standard F-test; rely on Welch's result."))
        if plots:
            with st.expander("Show diagnostic plots"):
                cols = st.columns(len(out["qq"]) + (1 if plots == "qq+resid" else 0))
                for col, (name, values) in zip(cols, out["qq"].items()):
                    col.plotly_chart(qq_figure(name, values), width="stretch")
                if plots == "qq+resid":
                    fig = px.scatter(x=out["fitted"], y=out["resid"], labels={"x": "Fitted values", "y": "Residuals"},
                                     title="Residuals vs. fitted", color_discrete_sequence=[PALETTE[0]])
                    fig.add_hline(y=0, line_dash="dash", line_color="#57606A")
                    cols[-1].plotly_chart(style_fig(fig, 320), width="stretch")


def meaning_box(out: dict, decision: str):
    """⑤ Meaning: decision badge, bottom line, what the data means, business proposition, learn more."""
    with st.container(border=True):
        step_header(5, "Meaning: Business Proposition & What This Data Means")
        if decision == "Reject H0":
            bg, text = "#E6F4EA", "Reject H0: evidence of a difference/association"
        else:
            bg, text = "#F0F2F5", "Fail to reject H0: no evidence of a difference/association"
        st.markdown(f"<span style='background:{bg};padding:0.3rem 0.7rem;border-radius:0.4rem;"
                    f"font-weight:600'>{text}</span>", unsafe_allow_html=True)
        st.markdown(f"**Bottom line:** {out['bottom']}")
        st.markdown("##### What This Data Means")
        st.markdown(out["means"])
        st.markdown("##### Actionable Business Proposition for Netflix")
        st.markdown(out["proposition"])
        if out["learn_more"]:
            with st.expander("Learn more"):
                st.markdown(out["learn_more"])


def test_page_slots():
    """Containers in reading order: question, hypotheses, [parameters | assumptions], result, meaning."""
    q_slot, h_slot = st.container(), st.container()
    left, a_slot = st.columns([1, 3])
    res = st.container()
    return q_slot, h_slot, left, a_slot, res


def takeaways_box(md: str):
    with st.container(border=True):
        st.markdown("#### Key Takeaways & What This Means")
        st.markdown(md)


# ----------------------------------------------------------------------- Overview
with tabs[0]:
    st.title("Interactive Statistics Lab")
    st.caption(f"Netflix content-strategy dataset (data/{sc.DATA_FILE}) · Business Statistics term project")
    st.markdown(f"#### Final sample size: **n = {len(df):,} titles** "
                f"<span style='color:#57606A;font-size:0.9rem'>(after cleaning {report.get('rows_in', 0):,} rows "
                f"read; {report.get('duplicates', 0)} duplicate titles removed)</span>", unsafe_allow_html=True)
    with st.container(border=True):
        st.markdown("#### How to read this app")
        st.markdown(
            "- Pick a tab at the top; each test page reads top to bottom: "
            "① Question → ② Hypotheses → ③ Assumptions → ④ Result → ⑤ Meaning.\n"
            "- A green badge means the result is statistically significant at α = 0.05; "
            "grey means no evidence of a difference.\n"
            "- The research questions below say which tab and selections answer each one."
        )
    with st.container(border=True):
        st.markdown("#### Research Questions")
        st.caption(sc.RQ_METHOD_NOTE)
        rq = research_questions(df)
        cols = ["#", "Question", "Why it matters", "Tab", "Selections", "Answer", "Result (α = 0.05)",
                "Survives Holm?"]
        for theme, purpose in sc.RQ_THEMES.items():
            with st.expander(f"{theme}: {purpose}", expanded=True):
                st.dataframe(rq.loc[rq["Theme"] == theme, cols], hide_index=True, width="stretch",
                             column_config={"#": st.column_config.TextColumn(width="small"),
                                            "Question": st.column_config.TextColumn(width="large"),
                                            "Answer": st.column_config.TextColumn(width="large")})
    c1, c2 = st.columns([2, 3])
    with c1:
        with st.container(border=True):
            st.markdown("**Analytical workflow**")
            st.markdown(
                "- **Variable Types** — classify each variable as numeric or categorical\n"
                "- **Moments & Shape** — mean, variance, skewness, kurtosis\n"
                "- **Two-Sample t-Test** — compare two group means (Welch)\n"
                "- **One-Way ANOVA** — compare three or more group means\n"
                "- **Chi-Square Independence** — association between categorical variables\n"
                "- **Multiple Regression** — which effects survive holding the others constant\n"
                "- **Automated Interpretation** — plain-English decision at α = 0.05"
            )
    with c2:
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Titles (n)", f"{len(df):,}")
        m2.metric("Variables", len(available(sc.ANALYSIS_COLS)))
        m3.metric("Numeric", len(available(sc.NUMERIC_COLS)))
        m4.metric("Categorical", len(available(sc.CATEGORICAL_COLS)))
        summary = pd.DataFrame({
            "Type": [sc.variable_type(c) for c in df.columns],
            "Non-null": df.notna().sum(),
            "Unique": df.nunique(),
        }, index=df.columns)
        st.dataframe(summary, width="stretch")

    with st.container(border=True):
        st.markdown("#### Data Quality & Sampling")
        q1, q2 = st.columns([3, 2])
        with q1:
            st.markdown("**Cleaning log**")
            st.code(sc.cleaning_log(source, report), language="text")
        with q2:
            st.markdown("**Missing values after cleaning**")
            miss = df[available(sc.ANALYSIS_COLS)].isna().sum()
            st.dataframe(pd.DataFrame({"Missing": miss, "% of n": (miss / max(len(df), 1) * 100).round(1)}),
                         width="stretch")
        st.info(sc.SAMPLING_NOTE, icon="ℹ️")

    with st.expander("Glossary"):
        st.markdown("\n".join(f"- **{term}**: {text}" for term, text in sc.GLOSSARY.items()))

    st.subheader("Data preview")
    f1, f2 = st.columns([2, 3])
    query = f1.text_input("Search titles", placeholder="Type part of a title…")
    filters = {}
    fcols = f2.columns(len(available(sc.CATEGORICAL_COLS)) or 1)
    for slot, col in zip(fcols, available(sc.CATEGORICAL_COLS)):
        levels = sc.ordered_levels(df[col], col)
        filters[col] = slot.multiselect(col, levels, default=levels, key=f"ov_{col}")
    view = df
    if query:
        view = view[view["Title"].astype(str).str.contains(query, case=False, regex=False)]
    for col, chosen in filters.items():
        view = view[view[col].astype(str).isin(chosen)]
    st.caption(f"Showing n = {len(view)} of {len(df)} rows")
    st.dataframe(view, width="stretch", hide_index=True, height=380)


# ----------------------------------------------------------------- Variable Types
with tabs[1]:
    st.caption("What this page shows: whether each variable is numeric or categorical, and the summary that fits its type.")
    left, right = st.columns([1, 3])
    with left:
        with st.container(border=True):
            st.markdown("**Parameters**")
            var = st.selectbox("Select Variable", available(sc.ANALYSIS_COLS), key="vt_var")
    with right:
        if sc.variable_type(var) == "Numeric":
            d = sc.describe_numeric(df[var])
            with st.container(border=True):
                st.markdown("**Type: Numeric Variable**")
                st.code(f"{'n':<22}{d['n']:>14,}\n{'Mean':<22}{d['mean']:>14,.3f}\n"
                        f"{'Median':<22}{d['median']:>14,.3f}\n{'Standard Deviation':<22}{d['sd']:>14,.3f}\n"
                        f"{'IQR (Q3 - Q1)':<22}{d['iqr']:>14,.3f}\n{'Min / Max':<22}"
                        f"{d['min']:>14,.1f} / {d['max']:,.1f}", language="text")
            fig = histogram(df, var, 30, f"Histogram of {var}")
        else:
            tab = sc.describe_categorical(df[var], var)
            with st.container(border=True):
                st.markdown("**Type: Categorical Variable**")
                st.code(f"{'Category':<22}{'Count':>8}{'Percent':>10}\n" + "\n".join(
                    f"{idx:<22}{row.Count:>8}{row.Percent:>9.1f}%" for idx, row in tab.iterrows())
                    + f"\n{'Total':<22}{tab.Count.sum():>8}{100:>9.1f}%", language="text")
            fig = px.bar(tab.reset_index(names=var), x=var, y="Count", text="Count", color=var,
                         color_discrete_map=color_map(list(tab.index)), title=f"Frequencies of {var}")
            fig.update_layout(showlegend=False)
        st.plotly_chart(style_fig(fig), width="stretch")
        with st.container(border=True):
            st.markdown("**Why This Metric?**")
            st.markdown(
                "Numeric (quantitative) variables are measured on an interval/ratio scale, so arithmetic is "
                "meaningful: the **mean** summarises the centre and the **variance / standard deviation** "
                "measure spread, with the **median and IQR** as robust alternatives when data are skewed. "
                "Categorical (qualitative) variables only label groups — averaging “Movie” and “TV Show” is "
                "meaningless — so we summarise them with **frequencies and proportions**."
            )
        takeaways_box(sc.variable_takeaways(df, var))


# --------------------------------------------------------- Moments & Distribution
with tabs[2]:
    st.caption("What this page shows: the centre, spread, asymmetry and tail weight of a numeric variable, and what they mean in practice.")
    left, right = st.columns([1, 3])
    with left:
        with st.container(border=True):
            st.markdown("**Parameters**")
            mvar = st.selectbox("Select Numeric Variable", available(sc.NUMERIC_COLS), key="mo_var")
    with right:
        m = sc.moments(df[mvar])
        k1, k2, k3, k4 = st.columns(4)
        cards = [
            (k1, "1st Moment", "Mean", f"{m['mean']:,.2f}", "Center of the distribution"),
            (k2, "2nd Moment", "Variance", f"{m['var']:,.2f}", f"SD = {m['sd']:,.2f} · IQR = {m['iqr']:,.2f}"),
            (k3, "3rd Moment", "Skewness", f"{m['skew']:.3f}", "Tail asymmetry (0 = symmetric)"),
            (k4, "4th Moment", "Kurtosis", f"{m['kurt']:.3f}", "Excess kurtosis (0 = normal)"),
        ]
        for slot, label, name, value, sub in cards:
            with slot, st.container(border=True):
                st.markdown(f"<div class='card-label'>{label}</div>", unsafe_allow_html=True)
                st.metric(name, value)
                st.caption(sub)
        fig = histogram(df, mvar, 35, f"Distribution of {mvar} (n = {m['n']})", opacity=0.85)
        fig.add_vline(x=m["mean"], line_dash="dash", line_color=MEAN_COLOR, line_width=2.5,
                      annotation_text=f"Mean {m['mean']:,.2f}", annotation_position="top right",
                      annotation_font_color=MEAN_COLOR)
        fig.add_vline(x=m["median"], line_dash="dash", line_color=MEDIAN_COLOR, line_width=2.5,
                      annotation_text=f"Median {m['median']:,.2f}", annotation_position="top left",
                      annotation_font_color=MEDIAN_COLOR)
        st.plotly_chart(style_fig(fig, 420), width="stretch")
        interpretation(sc.interpret_moments(m, mvar), "Automated Interpretation")
        takeaways_box(sc.moments_takeaways(df, mvar, m))


# ------------------------------------------------------------- Two-Sample t-Test
with tabs[3]:
    q_slot, h_slot, left, a_slot, res = test_page_slots()
    with left:
        with st.container(border=True):
            st.markdown("**Parameters**")
            tg = st.selectbox("Grouping Variable (2 Levels)", available(sc.T_TEST_GROUPS), key="tt_group")
            tv = st.selectbox("Numeric Variable", available(sc.TEST_VALUE_COLS), key="tt_value")
            tsub = subset_picker("tt_subset", tg)
            st.caption("Welch's test does not assume equal variances. Two-sided, α = 0.05.")
    tdf = sc.subset_by_format(df, tsub)
    question_box(q_slot, "t", {"group": tg, "value": tv}, tsub, f"Exploring: does {tv} differ by {tg}?")
    hypotheses_box(h_slot, sc.t_test_hypotheses(tg, tv, sc.ordered_levels(tdf[tg], tg), tsub))
    with res:
        step_header(4, "Result")
        if r := run_or_warn(sc.welch_t_test, tdf, tg, tv):
            if caveat := sc.duration_caveat(tv, tg, tsub):
                st.warning(caveat, icon="⚠️")
            st.code(r["text"], language="text")
            group_boxplot(tdf, tg, tv, r["levels"], r["means"], tsub)
    if r:
        assumptions_box(a_slot, sc.t_test_assumptions(tdf, tg, tv), "qq")
        meaning_box(sc.interpret_t_test(r, tdf), r["decision"])


# ----------------------------------------------------------------- One-Way ANOVA
with tabs[4]:
    q_slot, h_slot, left, a_slot, res = test_page_slots()
    with left:
        with st.container(border=True):
            st.markdown("**Parameters**")
            ag = st.selectbox("Grouping Variable (3+ Levels)", available(sc.ANOVA_GROUPS), key="an_group")
            av = st.selectbox("Numeric Variable", available(sc.TEST_VALUE_COLS), key="an_value")
            asub = subset_picker("an_subset", ag)
            st.caption("F-test via scipy.stats.f_oneway, α = 0.05.")
    adf = sc.subset_by_format(df, asub)
    question_box(q_slot, "anova", {"group": ag, "value": av}, asub, f"Exploring: does {av} differ by {ag}?")
    hypotheses_box(h_slot, sc.anova_hypotheses(ag, av, sc.ordered_levels(adf[ag], ag), asub))
    with res:
        step_header(4, "Result")
        if r := run_or_warn(sc.one_way_anova, adf, ag, av):
            if caveat := sc.duration_caveat(av, ag, asub):
                st.warning(caveat, icon="⚠️")
            st.code(r["text"], language="text")
            group_boxplot(adf, ag, av, r["levels"], r["summary"]["Mean"], asub)
            tk = None
            if r["p"] < sc.ALPHA:
                tk = tukey(adf, ag, av)
                with st.container(border=True):
                    st.markdown("#### Post-hoc: Tukey HSD")
                    st.caption("The F-test says at least one tier differs; Tukey HSD shows which pairs do, while "
                               "keeping the family-wise error rate at α = 0.05.")
                    st.code(tk["text"], language="text")
                    t = tk["table"]
                    st.plotly_chart(ci_chart(t["Comparison"], t["diff"], t["lwr"], t["upr"], t["Significant"],
                                             "Pairwise differences in means (95% family-wise CI)",
                                             f"Difference in mean {av}"), width="stretch")
            else:
                st.caption("Post-hoc comparisons not run: the F-test is not significant.")
    if r:
        assumptions_box(a_slot, sc.anova_assumptions(adf, ag, av), "qq", r["decision"])
        meaning_box(sc.interpret_anova(r, tk, adf), r["decision"])


# --------------------------------------------------------------- Chi-Square Test
with tabs[5]:
    q_slot, h_slot, left, a_slot, res = test_page_slots()
    with left:
        with st.container(border=True):
            st.markdown("**Parameters**")
            cr = st.selectbox("Row Variable (Categorical)", available(sc.CHI_ROW_COLS), key="cs_row")
            cc = st.selectbox("Column Variable (Categorical)", available(sc.CHI_COL_COLS), key="cs_col")
            st.caption("Pearson chi-square without continuity correction, α = 0.05.")
    question_box(q_slot, "chi", {"row": cr, "col": cc}, "All titles", f"Exploring: are {cr} and {cc} related?")
    hypotheses_box(h_slot, sc.chi_square_hypotheses(cr, cc))
    with res:
        step_header(4, "Result")
        if r := run_or_warn(sc.chi_square, df, cr, cc):
            st.code(r["text"], language="text")
            o, e = st.columns(2)
            with o, st.container(border=True):
                st.markdown("**Observed Frequencies**")
                obs = r["observed"].copy()
                obs["Total"] = obs.sum(axis=1)
                obs.loc["Total"] = obs.sum()
                st.dataframe(obs, width="stretch")
            with e, st.container(border=True):
                st.markdown("**Expected Frequencies** (E_ij = row total × column total / n)")
                st.dataframe(r["expected"].style.format("{:.2f}").highlight_between(
                    left=0, right=4.999, color="#FFE0E0"), width="stretch")
            long = r["row_prop"].reset_index(names=cr).melt(id_vars=cr, var_name=cc, value_name="Proportion")
            levels = list(r["observed"].columns)
            fig = px.bar(long, x=cr, y="Proportion", color=cc, barmode="stack", text_auto=".0%",
                         category_orders={cc: levels, cr: list(r["observed"].index)},
                         color_discrete_map=color_map(levels),
                         title=f"Proportion of {cc} within each {cr}")
            fig.update_yaxes(tickformat=".0%", range=[0, 1])
            st.plotly_chart(style_fig(fig), width="stretch")
    if r:
        assumptions_box(a_slot, sc.chi_square_assumptions(r), "")
        meaning_box(sc.interpret_chi_square(r, df), r["decision"])


# ------------------------------------------------------------ Multiple Regression
with tabs[6]:
    q_slot, h_slot, left, a_slot, res = test_page_slots()
    with left:
        with st.container(border=True):
            st.markdown("**Parameters**")
            ro = st.selectbox("Outcome (Numeric)", available(sc.TEST_VALUE_COLS), key="rg_outcome")
            rp = st.multiselect("Predictors (Categorical)", available(sc.REGRESSION_PREDICTORS),
                                default=available(sc.REGRESSION_PREDICTORS), key="rg_predictors")
            st.caption("OLS with dummy coding; each coefficient is the difference from the reference level, "
                       "holding the other predictors constant. α = 0.05.")
    question_box(q_slot, "reg", {"outcome": ro, "predictors": rp}, "All titles", f"Exploring: what drives {ro}?")
    hypotheses_box(h_slot, sc.regression_hypotheses({"outcome": ro}))
    with res:
        step_header(4, "Result")
        r = run_or_warn(sc.ols_regression, df, ro, rp)
        if r:
            st.code(r["text"], language="text")
            c = r["coef"].drop(index="(Intercept)")
            labels = [f"{p}: {lv} vs. {r['refs'][p]}" for p, lv in zip(c["predictor"], c["level"])]
            st.plotly_chart(ci_chart(labels, c["Estimate"], c["lwr"], c["upr"], c["Pr(>|t|)"] < sc.ALPHA,
                                     f"Adjusted effects on {ro} (95% CI; red = significant)",
                                     f"Change in {ro} vs. reference level"), width="stretch")
    if r:
        assumptions_box(a_slot, sc.regression_assumptions(r), "qq+resid")
        meaning_box(sc.interpret_regression(r), r["decision"])
