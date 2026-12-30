"""Interactive Kepler light-curve and exploratory-feature dashboard."""
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.prepare import PreparationOptions, fold_curve, load_curve
from src.features import calculate_features
from src.queries import read_features

st.set_page_config(page_title="Exoplanet light curves", page_icon="🔭", layout="wide")
st.title("🔭 Exoplanet light-curve explorer")
st.caption("Kepler labelled time series · Educational analysis of transit-like signals")
st.info("A brightness dip is a candidate signal, not confirmation of a planet. Observation indices are not physical time.")

@st.cache_data
def features():
    return read_features()

try:
    df = features()
except Exception as exc:
    st.error(f"Could not load the data: {exc}")
    st.stop()

if df.empty:
    st.warning("The feature table is empty. Run python -m src.features.")
    st.stop()

df["class"] = df["label"].map({1: "1 · Negative", 2: "2 · Positive"}).fillna("Unknown")
settings = df["preprocessing_settings"].dropna().unique()
st.sidebar.header("Explore")
page = st.sidebar.radio("Page", ["Dataset overview", "Light-curve explorer", "Statistical analysis", "Candidate exploration"])
if st.sidebar.button("Reload data"):
    st.cache_data.clear()
    st.rerun()
with st.sidebar.expander("Feature settings"):
    for setting in settings:
        try:
            st.json(json.loads(setting))
        except (TypeError, ValueError):
            st.code(str(setting))
    st.caption("Feature version: " + ", ".join(map(str, df["feature_version"].dropna().unique())))

feature_labels = {
    "median_flux": "Median flux", "std_flux": "Standard deviation", "mad_flux": "Median absolute deviation",
    "min_flux": "Minimum flux", "q05_flux": "5th percentile", "skewness": "Skewness",
    "dip_depth": "Median-to-minimum dip depth", "below_threshold_count": "Points below threshold",
    "longest_below_threshold_run": "Longest below-threshold run", "lag1_autocorrelation": "Lag-one autocorrelation",
}

if page == "Dataset overview":
    st.header("Dataset overview")
    a, b, c, d = st.columns(4)
    a.metric("Stars", f"{len(df):,}")
    b.metric("Positive labels", f"{(df.label == 2).sum():,}")
    c.metric("Train / test", f"{(df.split == 'train').sum():,} / {(df.split == 'test').sum():,}")
    d.metric("Invalid raw readings", f"{int(df.invalid_count.sum()):,}")
    st.caption(f"Interpretation: {(df.label == 2).sum() / len(df):.1%} of stars have a positive supplied label; the classes are imbalanced.")
    counts = df.groupby(["split", "class"], observed=True).size().reset_index(name="stars")
    st.plotly_chart(px.bar(counts, x="split", y="stars", color="class", barmode="group", title="Label distribution by split", text_auto=True), width="stretch")
    positives = df[df.label == 2].groupby("split").size()
    st.write(f"**Analysis:** The dataset contains {len(df):,} stars, of which {(df.label == 2).sum():,} ({(df.label == 2).mean():.2%}) have positive supplied labels. The training split contains {positives.get('train', 0):,} positives and the test split contains {positives.get('test', 0):,}. Negative examples dominate the bars, so raw counts can obscure the positive class. The small number of positives makes comparisons and later model evaluation uncertain.")
    st.dataframe(counts, hide_index=True, width="stretch")
    st.caption("Quality counts reflect the feature-generation run; the loader validates flux before ingestion. Labels come from the source dataset.")

elif page == "Light-curve explorer":
    st.header("Light-curve explorer")
    split = st.selectbox("Dataset split", ["train", "test"])
    subset = df[df.split == split]
    star = st.selectbox("Star ID", subset.star_id.tolist())
    selected = subset[subset.star_id == star].iloc[0]
    st.caption(f"Supplied label: {selected['class']} · Source row: {selected['source_row']}")
    with st.expander("Curve preparation", expanded=True):
        x, y, z = st.columns(3)
        interpolate = x.checkbox("Interpolate interior gaps")
        normalize = y.checkbox("Robust normalization")
        detrend = z.checkbox("Subtract rolling median")
        window = st.number_input("Rolling window (observations, odd)", min_value=3, max_value=3197, value=101, step=2, disabled=not detrend)
    try:
        curve = load_curve(star, split, options=PreparationOptions(interpolate, int(window) if detrend else None, normalize))
    except (ValueError, OSError) as exc:
        st.error(str(exc))
        st.stop()
    fig = go.Figure()
    fig.add_scatter(x=curve.data.observation_index, y=curve.data.raw_flux, name="Raw flux", mode="lines")
    st.plotly_chart(fig.update_layout(title="Raw light curve", xaxis_title="Observation index", yaxis_title="Supplied flux"), width="stretch")
    valid_raw = curve.data.raw_flux.dropna()
    if not valid_raw.empty:
        st.write(f"**Analysis:** This curve contains {len(valid_raw):,} available readings, with a median of {valid_raw.median():.3g} and a range from {valid_raw.min():.3g} to {valid_raw.max():.3g}. Changes relative to the local baseline can reflect stellar variability, instrumental effects, or potential transits. Inspect the shape and recurrence of low points across the full curve. The horizontal axis is observation index, and flux units have not been established.")
    else:
        st.write("**Analysis:** No finite raw readings are available for this star. A light curve cannot be interpreted until usable observations are available.")
    fig2 = go.Figure()
    fig2.add_scatter(x=curve.data.observation_index, y=curve.data.prepared_flux, name="Prepared flux", mode="lines")
    threshold = calculate_features(curve)["dip_threshold"]
    if threshold is not None:
        dips = curve.data[curve.data.prepared_flux < threshold]
        fig2.add_scatter(x=dips.observation_index, y=dips.prepared_flux, name="Below 3-scaled-MAD threshold", mode="markers")
        fig2.add_hline(y=threshold, line_dash="dash", line_color="red")
    st.plotly_chart(fig2.update_layout(title="Prepared light curve", xaxis_title="Observation index", yaxis_title="Prepared flux"), width="stretch")
    if threshold is None:
        st.write("**Analysis:** A dip threshold is unavailable because the prepared curve has insufficient robust spread or no valid values. No low points can be highlighted using this rule. Review the original curve and preparation settings before interpreting this result. An unavailable threshold is not evidence for or against a transit.")
    else:
        st.write(f"**Analysis:** {len(dips):,} of {curve.data.prepared_flux.notna().sum():,} prepared observations fall below the exploratory threshold of {threshold:.3g}. The red line is three scaled median absolute deviations below the prepared median; markers identify readings below it. Normalization, detrending, and interpolation can change this result. Low readings alone do not establish periodicity or confirm a planet.")
    st.subheader("Phase-folded light curve")
    st.caption("Enter a trial period and reference observation to align repeated cycles; these values are in observation intervals, not days.")
    pcol, ecol, bcol = st.columns(3)
    period = pcol.number_input("Trial period (observations)", min_value=2.0, max_value=float(len(curve.data)), value=100.0, step=1.0)
    epoch = ecol.number_input("Reference observation", min_value=1.0, max_value=float(len(curve.data)), value=1.0, step=1.0)
    bins = bcol.slider("Phase bins", 10, 100, 50, 5)
    points, binned = fold_curve(curve.data, period, epoch, bins)
    folded = go.Figure()
    folded.add_scattergl(x=points.phase, y=points.prepared_flux, mode="markers", name="Observations", marker={"size": 4, "opacity": 0.3})
    folded.add_scatter(x=binned.phase, y=binned.median_flux, mode="markers", name="Bin medians", marker={"size": 7, "color": "red"}, customdata=binned["count"], hovertemplate="Phase: %{x:.3f}<br>Median: %{y:.3g}<br>Count: %{customdata}<extra></extra>")
    st.plotly_chart(folded.update_layout(xaxis_title="Phase (cycles)", yaxis_title="Prepared flux", title="Folded on the selected trial period"), width="stretch")
    cycles = (curve.data.observation_index.max() - curve.data.observation_index.min()) / period
    st.write(f"**Analysis:** The selected period of {period:g} observation intervals spans approximately {cycles:.1f} cycles in this record. The plot overlays {len(points):,} finite readings, and red points summarize {len(binned):,} populated phase bins. A narrow dip aligned across multiple cycles can motivate further investigation; inspect bin counts and compare alternative periods. Folding on a chosen period can also align noise, so this graph alone cannot confirm periodicity or a planet.")
    st.caption("Folding assumes evenly spaced observations; cadence and missing observation times have not been verified. Test alternative periods and inspect the original curve.")
    st.caption("Curve settings above apply only to this display. The feature table uses the settings shown in the sidebar.")
    st.json(curve.metadata)
    st.dataframe(curve.data, hide_index=True, width="stretch")
    st.caption(f"Interpretation: {curve.metadata['invalid_count']:,} raw readings were invalid and {curve.metadata['interpolated_count']:,} were interpolated.")

elif page == "Statistical analysis":
    st.header("Statistical analysis")
    split = st.multiselect("Dataset splits", ["train", "test"], default=["train"])
    selected_classes = st.multiselect("Supplied labels", sorted(df["class"].unique()), default=sorted(df["class"].unique()))
    filtered = df[df.split.isin(split) & df["class"].isin(selected_classes)]
    feature = st.selectbox("Feature", list(feature_labels), format_func=lambda x: feature_labels[x])
    if filtered.empty or filtered[feature].dropna().empty:
        st.warning("No values match these filters.")
    else:
        st.plotly_chart(px.histogram(filtered, x=feature, color="class", barmode="overlay", marginal="box", labels={feature: feature_labels[feature]}, title="Feature distribution"), width="stretch")
        available = filtered[feature].dropna()
        group_summary = filtered.groupby("class", observed=True)[feature].agg(["count", "median"])
        group_text = "; ".join(f"{name}: {int(row['count']):,} values, median {row['median']:.3g}" for name, row in group_summary.iterrows() if row['count'])
        st.write(f"**Analysis:** The selected feature has {len(available):,} available values, with an overall median of {available.median():.3g} and a middle 50% from {available.quantile(.25):.3g} to {available.quantile(.75):.3g}. By label, {group_text}. The histogram shows counts rather than normalized proportions, so the larger class will usually dominate. Overlap or separation is exploratory and should be assessed with the small positive sample in mind.")
        st.dataframe(filtered.groupby(["split", "class"], observed=True)[feature].describe(), width="stretch")
        st.caption("Interpretation: Group summaries show the spread and sample size for each split and supplied label.")
        xcol, ycol = st.columns(2)
        fx = xcol.selectbox("X axis", list(feature_labels), index=1, format_func=lambda x: feature_labels[x])
        fy = ycol.selectbox("Y axis", list(feature_labels), index=6, format_func=lambda x: feature_labels[x])
        st.plotly_chart(px.scatter(filtered, x=fx, y=fy, color="class", hover_data=["star_id", "split"], labels=feature_labels, title="Compare features"), width="stretch")
        pairs = filtered[[fx, fy]].dropna()
        st.write(f"**Analysis:** Each point represents one star; {len(pairs):,} of {len(filtered):,} selected stars have values for both axes. The horizontal axis shows {feature_labels[fx].lower()} and the vertical axis shows {feature_labels[fy].lower()}, colored by the supplied label. Look for overlap, clusters, and isolated points, then inspect individual stars rather than treating the extremes as discoveries. Differences in sample size and preprocessing affect the apparent pattern, which does not establish causation.")
    st.caption("Classes are heavily imbalanced; counts and distributions should be interpreted together.")

else:
    st.header("Candidate exploration")
    st.write("Rank stars by an individual exploratory measure. A higher rank is not a probability or a confirmed discovery.")
    split = st.selectbox("Dataset split", ["train", "test"])
    metric = st.selectbox("Rank by", ["dip_depth", "below_threshold_count", "longest_below_threshold_run"], format_func=lambda x: feature_labels[x])
    ranked = df[df.split == split].dropna(subset=[metric]).sort_values(metric, ascending=False)
    limit = st.slider("Number of stars", 5, 100, 20, 5)
    st.dataframe(ranked[["star_id", "class", metric, "dip_threshold", "valid_count"]].head(limit), hide_index=True, width="stretch")
    if ranked.empty:
        st.caption("Interpretation: No stars have a defined value for this ranking measure.")
    else:
        st.caption(f"Interpretation: {ranked.iloc[0]['star_id']} ranks highest for {feature_labels[metric].lower()} ({ranked.iloc[0][metric]:.3g}); inspect its light curve before drawing conclusions.")
    st.caption("Thresholds and dip depth use the feature-table preprocessing settings. Select a star in the light-curve explorer to inspect its curve.")
