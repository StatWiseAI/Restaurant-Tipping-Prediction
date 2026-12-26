# Restaurant Tipping — Driver Analysis (StatWise AI)
import re as _re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

import statwise_ai as ai
from statwise_theme import NAVY, ORANGE, apply_skin, footer, kpi_row, note, style_fig

apply_skin("Restaurant Tipping — Driver Analysis", "🍽")

# reuse the validated engine shipped under src/
sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
import engine  # noqa: E402

EXAMPLE = Path(__file__).parent / "data" / "Restaurant_Tipping_Dataset_ML.xlsx"


def load_data():
    if st.session_state.get("df") is not None:
        return st.session_state.df, "your uploaded file"
    return engine.validate(pd.read_excel(EXAMPLE, sheet_name=0)), "the bundled example dataset (550 transactions)"


with st.sidebar:
    st.subheader("Data source")
    src = st.radio("Choose", ["Example dataset", "Upload my own data"], horizontal=True)
    if src == "Upload my own data":
        up = st.file_uploader("CSV or Excel", type=["csv", "xlsx"])
        if up is not None:
            try:
                st.session_state.df = engine.validate(engine.read_any(up, up.name))
                st.success(f"Loaded {len(st.session_state.df):,} rows.")
            except engine.DataError as e:
                st.session_state.df = None
                st.error(str(e), icon="⚠️")
        if st.button("↩ Back to example data"):
            st.session_state.df = None
            st.rerun()
    if st.session_state.get("df") is None:
        st.download_button("⬇ Download data template (CSV)", engine.template_csv(),
                           "tipping_template.csv", "text/csv")

df, source_label = load_data()
df = engine.add_derived(df)

t1, t2, t3, t4, t5 = st.tabs(["📊 Overview", "🧠 Tip drivers (ML)", "👥 Segments",
                              "🤖 AI assistant", "📖 Data structure"])

with t1:
    kpi_row([("Transactions", f"{len(df):,}", "served bills in the dataset"),
             ("Total tipping", f"€{df['tip_amount'].sum():,.0f}", "sum of all tips"),
             ("Average tip", f"€{df['tip_amount'].mean():.2f}", "per transaction"),
             ("Average tip rate", f"{df['tip_percentage'].mean():.1f}%", "share of the bill")])
    note(f"Active dataset: <b>{source_label}</b>.")
    c1, c2 = st.columns(2)
    with c1:
        fig = px.histogram(df, x="tip_percentage", nbins=40, color_discrete_sequence=[NAVY])
        st.plotly_chart(style_fig(fig, 320, legend_h=False), use_container_width=True)
        st.caption("Distribution of tipping rates — the classic long right tail.")
    with c2:
        seg = df.groupby("day_of_week")["tip_percentage"].mean().reindex(
            ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]).dropna()
        fig2 = px.bar(x=seg.index, y=seg.values, labels={"x": "", "y": "Avg tip %"},
                      color_discrete_sequence=[ORANGE])
        st.plotly_chart(style_fig(fig2, 320, legend_h=False), use_container_width=True)
        st.caption("Average tip rate by weekday.")

with t2:
    st.subheader("What actually drives the tip?")
    note("A random forest predicts the tip amount (€) from bill, party, service and context "
         "features. 25% of rows are held out for honest evaluation (cross-sectional data — "
         "a random split is appropriate here, unlike time-series projects).")
    fp = f"{len(df)}-{int(df['tip_amount'].sum() * 100)}"

    @st.cache_resource(show_spinner="Training the tipping model…")
    def fit(_df, _fp):
        return engine.train(_df)
    res = fit(df, fp)
    kpi_row([("R²", f"{res['r2']:.3f}", "variance explained (test)"),
             ("MAE", f"€{res['mae']:.2f}", "typical tip-prediction error"),
             ("RMSE", f"€{res['rmse']:.2f}", "sensitive to large misses"),
             ("Rows", f"{res['n_test']:,}", f"held out of {len(df):,}")])
    c1, c2 = st.columns(2)
    with c1:
        imp = res["importance"].sort_values()[-10:]
        fig = px.bar(x=imp.values, y=imp.index, orientation="h",
                     labels={"x": "Importance", "y": ""}, color_discrete_sequence=[NAVY])
        st.plotly_chart(style_fig(fig, 360, legend_h=False), use_container_width=True)
        st.caption("Top-10 drivers — expect the bill size to dominate, service quality to add real signal.")
    with c2:
        fig2 = px.scatter(x=res["actual"], y=res["predicted"], opacity=0.6,
                          labels={"x": "Actual tip (€)", "y": "Predicted tip (€)"},
                          color_discrete_sequence=[ORANGE])
        lim = [0, max(res["actual"].max(), res["predicted"].max()) * 1.05]
        fig2.add_shape(type="line", x0=lim[0], y0=lim[0], x1=lim[1], y1=lim[1],
                       line=dict(color=NAVY, dash="dash"))
        st.plotly_chart(style_fig(fig2, 360, legend_h=False), use_container_width=True)
        st.caption("Predicted vs actual on the held-out test rows; the dashed line is perfection.")

with t3:
    st.subheader("Segment comparison")
    dim = st.selectbox("Break down by", ["customer_type", "meal_type", "time_of_day",
                                         "special_occasion", "weather", "age_group"])
    g = df.groupby(dim).agg(tips=("tip_amount", "mean"),
                            rate=("tip_percentage", "mean"),
                            n=("tip_amount", "size")).reset_index()
    c1, c2 = st.columns(2)
    with c1:
        fig = px.bar(g, x=dim, y="tips", labels={"tips": "Avg tip (€)"},
                     color_discrete_sequence=[NAVY])
        st.plotly_chart(style_fig(fig, 340, legend_h=False), use_container_width=True)
    with c2:
        fig2 = px.bar(g, x=dim, y="rate", labels={"rate": "Avg tip %"},
                      color_discrete_sequence=[ORANGE])
        st.plotly_chart(style_fig(fig2, 340, legend_h=False), use_container_width=True)
    st.dataframe(g.round(2), use_container_width=True, hide_index=True)

with t4:
    ctx = ai.profile_summary(df[["total_bill", "tip_amount", "tip_percentage", "party_size",
                                 "service_rating", "wait_time_minutes", "meal_type", "day_of_week",
                                 "customer_type", "special_occasion", "weather"]])
    fb = ("<b>Built-in summary:</b><br>"
          + " · ".join((f"avg tip {df['tip_amount'].mean():.2f} € ({df['tip_percentage'].mean():.1f}%)",
                        f"best day: {df.groupby('day_of_week')['tip_percentage'].mean().idxmax()}",
                        f"strongest numeric driver: {df[['total_bill','party_size','service_rating','wait_time_minutes','tip_amount']].corr()['tip_amount'].drop('tip_amount').idxmax()}",
                        f"{len(df):,} transactions")))
    ai.ai_tab(ctx, fb, "tip")

with t5:
    st.subheader("Required data structure")
    note("Upload a file with at least these columns (extra columns are kept but ignored by the model). "
         "One row = one transaction. The example dataset ships with a Data_Dictionary sheet.")
    spec = pd.DataFrame({
        "Column": ["total_bill", "tip_amount", "num_items", "meal_type", "day_of_week", "time_of_day",
                    "party_size", "customer_type", "age_group", "wait_time_minutes", "service_rating",
                    "server_experience_years", "payment_method", "special_occasion", "weather"],
        "Type": ["number (€)"] * 2 + ["integer", "text", "text", "text", "integer", "text", "text",
                                       "number", "number", "number", "text", "text (Yes/No)", "text"],
        "Description": ["Total bill amount before the tip", "Tip amount in € (the prediction target)",
                        "Number of items ordered", "Lunch / Dinner", "Weekday name", "Morning / Lunch / Evening",
                        "Number of guests at the table", "Regular / Tourist", "Age bracket",
                        "Minutes from order to service", "1–5 service rating",
                        "Years of experience of the server", "Cash / Credit Card / …",
                        "Special occasion? Yes/No", "Sunny / Rainy / …"],
    })
    st.dataframe(spec, use_container_width=True, hide_index=True)
    st.download_button("⬇ Download CSV template", engine.template_csv(),
                       "tipping_template.csv", "text/csv")
    st.caption("Model pipeline: validate → encode categoricals (one-hot) → random forest on 75% of rows → "
               "evaluate on the held-out 25%. Retrains from scratch on every upload.")

footer()
