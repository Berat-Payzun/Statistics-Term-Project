"""Interactive Statistics Lab — Streamlit UI. Run with: streamlit run app.py"""

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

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


def color_map(col: str, levels: list[str]) -> dict:
    return {lv: PALETTE[i % len(PALETTE)] for i, lv in enumerate(levels)}


@st.cache_data(show_spinner="Loading data…")
def get_data():
    return sc.resolve_data()


# ------------------------------------------------------------------ sidebar / data
try:
    df, source, report = get_data()
except Exception as exc:  # noqa: BLE001 - show any load problem to the user, fall back to demo
    st.sidebar.error(f"Could not read data file: {exc}")
    df, source, report = sc.make_fallback_data(), sc.DEMO_SOURCE, sc.demo_report()

missing = [c for c in sc.ANALYSIS_COLS if c not in df.columns]
with st.sidebar:
    st.header("Data")
    st.caption("Loaded from the repository's data/ folder (all workbook sheets concatenated). Cleaning "
               "removes the template row, duplicate titles, and converts comma decimals in IMDb_Score.")
    st.success(f"{source}\n\nn = {len(df)} titles")
    if missing:
        st.warning("Missing expected columns: " + ", ".join(missing))
    st.caption(f"Significance level α = {sc.ALPHA}")

tabs = st.tabs(["Overview", "Variable Types", "Moments & Distribution",
                "Two-Sample t-Test", "One-Way ANOVA", "Chi-Square Test", "Multiple Regression"])


def available(cols):
    return [c for c in cols if c in df.columns]


def subset_picker(key: str, group: str) -> str:
    """Content Subset radio (hidden when grouping by Format itself, or when Format is absent)."""
    if group == "Format" or "Format" not in df.columns:
        return "All titles"
    return st.radio("Content Subset", list(sc.FORMAT_SUBSETS), key=key,
                    help="Duration is movie runtime vs. TV episode length; analyse one format to "
                         "avoid comparing the two.")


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


def interpretation(md: str, reject: bool | None = None):
    with st.container(border=True):
        st.markdown("#### Interpretation")
        st.markdown(md)


# ----------------------------------------------------------------------- Overview
with tabs[0]:
    st.title("Interactive Statistics Lab")
    st.caption("Netflix content-strategy dataset · Business Statistics term project")
    if report.get("simulated"):
        st.warning("**Demo data:** no data file was found in `data/`, so every result below comes from "
                   "300 simulated titles, not real Netflix data.", icon="⚠️")
    with st.container(border=True):
        st.markdown("#### Research Questions")
        st.caption("The business hypotheses this lab tests, with live results on the current data (α = 0.05). "
                   "Open the named tab for the full output.")
        st.dataframe(sc.answer_research_questions(df), hide_index=True, width="stretch",
                     column_config={"#": st.column_config.TextColumn(width="small"),
                                    "Business question": st.column_config.TextColumn(width="large"),
                                    "Hypotheses": st.column_config.TextColumn(width="large")})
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
            "Type": ["Numeric" if c in sc.NUMERIC_COLS else "Categorical" if c in sc.CATEGORICAL_COLS
                     else "Identifier" for c in df.columns],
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
    left, right = st.columns([1, 3])
    with left:
        with st.container(border=True):
            st.markdown("**Parameters**")
            var = st.selectbox("Select Variable", available(sc.ANALYSIS_COLS), key="vt_var")
    with right:
        if var in sc.NUMERIC_COLS:
            d = sc.describe_numeric(df[var])
            with st.container(border=True):
                st.markdown("**Type: Numeric Variable**")
                st.code(f"{'n':<22}{d['n']:>14,}\n{'Mean':<22}{d['mean']:>14,.3f}\n"
                        f"{'Median':<22}{d['median']:>14,.3f}\n{'Standard Deviation':<22}{d['sd']:>14,.3f}\n"
                        f"{'IQR (Q3 - Q1)':<22}{d['iqr']:>14,.3f}\n{'Min / Max':<22}"
                        f"{d['min']:>14,.1f} / {d['max']:,.1f}", language="text")
            fig = px.histogram(df, x=var, nbins=30, color_discrete_sequence=[PALETTE[0]],
                               title=f"Histogram of {var}")
            fig.update_traces(marker_line_color="white", marker_line_width=1)
            fig.update_yaxes(title="Frequency")
        else:
            tab = sc.describe_categorical(df[var], var)
            with st.container(border=True):
                st.markdown("**Type: Categorical Variable**")
                st.code(f"{'Category':<22}{'Count':>8}{'Percent':>10}\n" + "\n".join(
                    f"{idx:<22}{row.Count:>8}{row.Percent:>9.1f}%" for idx, row in tab.iterrows())
                    + f"\n{'Total':<22}{tab.Count.sum():>8}{100:>9.1f}%", language="text")
            fig = px.bar(tab.reset_index(names=var), x=var, y="Count", text="Count", color=var,
                         color_discrete_map=color_map(var, list(tab.index)), title=f"Frequencies of {var}")
            fig.update_layout(showlegend=False)
        st.plotly_chart(style_fig(fig), width="stretch")
        with st.container(border=True):
            st.markdown("**Why This Metric?**")
            st.markdown(
                "Numeric (quantitative) variables are measured on an interval/ratio scale, so arithmetic is "
                "meaningful: the **mean** summarises the centre and the **variance / standard deviation** "
                "measure spread, with the **median and IQR** as robust alternatives when data are skewed. "
                "Categorical (qualitative) variables only label groups — averaging “Movie” and “TV_Show” is "
                "meaningless — so we summarise them with **frequencies and proportions**."
            )


# --------------------------------------------------------- Moments & Distribution
with tabs[2]:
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
        fig = px.histogram(df, x=mvar, nbins=35, color_discrete_sequence=[PALETTE[0]],
                           title=f"Distribution of {mvar} (n = {m['n']})")
        fig.update_traces(marker_line_color="white", marker_line_width=1, opacity=0.85)
        fig.add_vline(x=m["mean"], line_dash="dash", line_color=MEAN_COLOR, line_width=2.5,
                      annotation_text=f"Mean {m['mean']:,.2f}", annotation_position="top right",
                      annotation_font_color=MEAN_COLOR)
        fig.add_vline(x=m["median"], line_dash="dash", line_color=MEDIAN_COLOR, line_width=2.5,
                      annotation_text=f"Median {m['median']:,.2f}", annotation_position="top left",
                      annotation_font_color=MEDIAN_COLOR)
        fig.update_yaxes(title="Frequency")
        st.plotly_chart(style_fig(fig, 420), width="stretch")
        with st.container(border=True):
            st.markdown("#### Automated Interpretation")
            st.markdown(sc.interpret_moments(m, mvar))


# ------------------------------------------------------------- Two-Sample t-Test
with tabs[3]:
    left, right = st.columns([1, 3])
    with left:
        with st.container(border=True):
            st.markdown("**Parameters**")
            tg = st.selectbox("Grouping Variable (2 Levels)", available(["Origin", "Format", "Release_Era"]),
                              key="tt_group")
            tv = st.selectbox("Numeric Variable", available(["IMDb_Score", "Duration", "IMDb_Votes"]),
                              key="tt_value")
            tsub = subset_picker("tt_subset", tg)
            st.caption("Welch's test does not assume equal variances. Two-sided, α = 0.05.")
    with right:
        try:
            tdf = sc.subset_by_format(df, tsub)
            r = sc.welch_t_test(tdf, tg, tv)
        except ValueError as exc:
            st.warning(str(exc))
        else:
            if caveat := sc.duration_caveat(tv, tg, tsub):
                st.warning(caveat, icon="⚠️")
            st.code(r["text"], language="text")
            fig = px.box(tdf.dropna(subset=[tg, tv]), x=tg, y=tv, color=tg, points="outliers",
                         category_orders={tg: r["levels"]}, color_discrete_map=color_map(tg, r["levels"]),
                         title=f"{tv} by {tg} · {tsub}")
            fig.add_trace(go.Scatter(x=r["levels"], y=list(r["means"]), mode="markers", name="Group mean",
                                     marker=dict(symbol="diamond", size=11, color="black")))
            st.plotly_chart(style_fig(fig), width="stretch")
            interpretation(sc.interpret_t_test(r))


# ----------------------------------------------------------------- One-Way ANOVA
with tabs[4]:
    left, right = st.columns([1, 3])
    with left:
        with st.container(border=True):
            st.markdown("**Parameters**")
            ag = st.selectbox("Grouping Variable (3+ Levels)", available(["Target_Age_Tier"]), key="an_group")
            av = st.selectbox("Numeric Variable", available(["IMDb_Score", "Duration", "IMDb_Votes"]),
                              key="an_value")
            asub = subset_picker("an_subset", ag)
            st.caption("F-test via scipy.stats.f_oneway, α = 0.05.")
    with right:
        try:
            adf = sc.subset_by_format(df, asub)
            r = sc.one_way_anova(adf, ag, av)
        except ValueError as exc:
            st.warning(str(exc))
        else:
            if caveat := sc.duration_caveat(av, ag, asub):
                st.warning(caveat, icon="⚠️")
            st.code(r["text"], language="text")
            fig = px.box(adf.dropna(subset=[ag, av]), x=ag, y=av, color=ag, points="outliers",
                         category_orders={ag: r["levels"]}, color_discrete_map=color_map(ag, r["levels"]),
                         title=f"{av} by {ag} · {asub}")
            fig.add_trace(go.Scatter(x=r["levels"], y=r["summary"]["Mean"].tolist(), mode="markers",
                                     name="Group mean", marker=dict(symbol="diamond", size=11, color="black")))
            st.plotly_chart(style_fig(fig), width="stretch")
            tk = None
            if r["p"] < sc.ALPHA:
                tk = sc.tukey_hsd(adf, ag, av)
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
            interpretation(sc.interpret_anova(r, tk))


# --------------------------------------------------------------- Chi-Square Test
with tabs[5]:
    left, right = st.columns([1, 3])
    with left:
        with st.container(border=True):
            st.markdown("**Parameters**")
            cr = st.selectbox("Row Variable (Categorical)", available(["Format", "Origin", "Release_Era"]),
                              key="cs_row")
            cc = st.selectbox("Column Variable (Categorical)", available(["Target_Age_Tier", "Origin", "Format"]),
                              key="cs_col")
            st.caption("Pearson chi-square without continuity correction, α = 0.05.")
    with right:
        try:
            r = sc.chi_square(df, cr, cc)
        except ValueError as exc:
            st.warning(str(exc))
        else:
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
            prop = r["observed"].div(r["observed"].sum(axis=1), axis=0).reset_index(names=cr)
            long = prop.melt(id_vars=cr, var_name=cc, value_name="Proportion")
            levels = list(r["observed"].columns)
            fig = px.bar(long, x=cr, y="Proportion", color=cc, barmode="stack", text_auto=".0%",
                         category_orders={cc: levels, cr: list(r["observed"].index)},
                         color_discrete_map=color_map(cc, levels),
                         title=f"Proportion of {cc} within each {cr}")
            fig.update_yaxes(tickformat=".0%", range=[0, 1])
            st.plotly_chart(style_fig(fig), width="stretch")
            interpretation(sc.interpret_chi_square(r))


# ------------------------------------------------------------ Multiple Regression
with tabs[6]:
    left, right = st.columns([1, 3])
    with left:
        with st.container(border=True):
            st.markdown("**Parameters**")
            ro = st.selectbox("Outcome (Numeric)", available(["IMDb_Score", "Duration", "IMDb_Votes"]),
                              key="rg_outcome")
            rp = st.multiselect("Predictors (Categorical)", available(sc.REGRESSION_PREDICTORS),
                                default=available(sc.REGRESSION_PREDICTORS), key="rg_predictors")
            st.caption("OLS with dummy coding; each coefficient is the difference from the reference level, "
                       "holding the other predictors constant. α = 0.05.")
    with right:
        try:
            r = sc.ols_regression(df, ro, rp)
        except ValueError as exc:
            st.warning(str(exc))
        else:
            st.code(r["text"], language="text")
            c = r["coef"].drop(index="(Intercept)")
            labels = [f"{p}: {lv} vs. {r['refs'][p]}" for p, lv in zip(c["predictor"], c["level"])]
            st.plotly_chart(ci_chart(labels, c["Estimate"], c["lwr"], c["upr"], c["Pr(>|t|)"] < sc.ALPHA,
                                     f"Adjusted effects on {ro} (95% CI; red = significant)",
                                     f"Change in {ro} vs. reference level"), width="stretch")
            interpretation(sc.interpret_regression(r))
