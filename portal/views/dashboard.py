"""Results Dashboard page — session analytics, charts, and export."""

from __future__ import annotations

import csv
import io
import json
from typing import TYPE_CHECKING

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

from portal.session import clear_results, get_results

if TYPE_CHECKING:
    from vozid.api.dependencies import ServiceContainer


def render(services: ServiceContainer) -> None:
    st.header("Results Dashboard")

    results = get_results()
    if not results:
        st.info("No test results yet. Run some tests in the **Test Runner** first.")
        return

    df = pd.DataFrame(results)

    # ------------------------------------------------------------------
    # Summary metrics
    # ------------------------------------------------------------------
    total = len(df)
    decisions = df["decision"].dropna()
    accept_count = (decisions == "ACCEPT").sum()
    accept_rate = accept_count / len(decisions) if len(decisions) > 0 else 0

    scores = df["biometric_score"].dropna()
    avg_score = scores.mean() if len(scores) > 0 else 0

    avg_latency = df["latency_ms"].mean()

    cols = st.columns(4)
    cols[0].metric("Total Tests", total)
    cols[1].metric("Accept Rate", f"{accept_rate:.1%}")
    cols[2].metric("Avg Score", f"{avg_score:.4f}")
    cols[3].metric("Avg Latency", f"{avg_latency:.0f} ms")

    st.divider()

    # ------------------------------------------------------------------
    # Filters
    # ------------------------------------------------------------------
    with st.expander("Filters", expanded=False):
        filter_cols = st.columns(3)

        with filter_cols[0]:
            ops = ["All"] + sorted(df["operation"].unique().tolist())
            selected_op = st.selectbox("Operation", ops)

        with filter_cols[1]:
            all_decisions = ["All"] + sorted(
                [d for d in df["decision"].dropna().unique().tolist()]
            )
            selected_dec = st.selectbox("Decision", all_decisions)

        with filter_cols[2]:
            score_range = st.slider(
                "Score range",
                min_value=0.0,
                max_value=1.0,
                value=(0.0, 1.0),
                step=0.01,
            )

    filtered = df.copy()
    if selected_op != "All":
        filtered = filtered[filtered["operation"] == selected_op]
    if selected_dec != "All":
        filtered = filtered[filtered["decision"] == selected_dec]

    if "biometric_score" in filtered.columns:
        score_mask = filtered["biometric_score"].isna() | (
            (filtered["biometric_score"] >= score_range[0])
            & (filtered["biometric_score"] <= score_range[1])
        )
        filtered = filtered[score_mask]

    # ------------------------------------------------------------------
    # Results table
    # ------------------------------------------------------------------
    st.subheader("Results")

    display_cols = [
        "timestamp",
        "operation",
        "decision",
        "biometric_score",
        "biometric_threshold",
        "liveness_outcome",
        "latency_ms",
        "error",
    ]
    available = [c for c in display_cols if c in filtered.columns]
    st.dataframe(filtered[available], use_container_width=True, hide_index=True)

    # ------------------------------------------------------------------
    # Charts
    # ------------------------------------------------------------------
    st.divider()
    st.subheader("Charts")

    chart_cols = st.columns(2)

    # Score distribution
    with chart_cols[0]:
        valid_scores = filtered["biometric_score"].dropna()
        if len(valid_scores) > 0:
            fig, ax = plt.subplots(figsize=(6, 3))
            ax.hist(valid_scores, bins=20, color="#3498db", edgecolor="white", alpha=0.8)
            threshold = services.settings.biometrics.similarity_threshold
            ax.axvline(threshold, color="#e74c3c", linestyle="--", label=f"Threshold ({threshold})")
            ax.set_title("Score Distribution", fontsize=10)
            ax.set_xlabel("Score")
            ax.set_ylabel("Count")
            ax.legend(fontsize=8)
            fig.tight_layout()
            st.pyplot(fig)
            plt.close(fig)
        else:
            st.caption("No scores to plot.")

    # Decision breakdown
    with chart_cols[1]:
        decision_counts = filtered["decision"].dropna().value_counts()
        if len(decision_counts) > 0:
            fig, ax = plt.subplots(figsize=(6, 3))
            colors = {"ACCEPT": "#27ae60", "REJECT": "#e74c3c"}
            bar_colors = [colors.get(d, "#95a5a6") for d in decision_counts.index]
            ax.bar(decision_counts.index, decision_counts.values, color=bar_colors, edgecolor="white")
            ax.set_title("Decision Breakdown", fontsize=10)
            ax.set_ylabel("Count")
            fig.tight_layout()
            st.pyplot(fig)
            plt.close(fig)
        else:
            st.caption("No decisions to plot.")

    chart_cols2 = st.columns(2)

    # Per-subsystem pass rate
    with chart_cols2[0]:
        all_sub_results = []
        for row_subs in filtered["subsystem_results"]:
            if isinstance(row_subs, list):
                all_sub_results.extend(row_subs)

        if all_sub_results:
            sub_df = pd.DataFrame(all_sub_results)
            non_skipped = sub_df[~sub_df["skipped"]]
            if not non_skipped.empty:
                pass_rates = non_skipped.groupby("subsystem")["passed"].mean()
                fig, ax = plt.subplots(figsize=(6, 3))
                ax.bar(pass_rates.index, pass_rates.values, color="#2980b9", edgecolor="white")
                ax.set_title("Subsystem Pass Rate", fontsize=10)
                ax.set_ylabel("Pass Rate")
                ax.set_ylim(0, 1)
                ax.tick_params(axis="x", rotation=30)
                fig.tight_layout()
                st.pyplot(fig)
                plt.close(fig)
            else:
                st.caption("All subsystem checks were skipped.")
        else:
            st.caption("No subsystem data.")

    # Latency over time
    with chart_cols2[1]:
        if "latency_ms" in filtered.columns and len(filtered) > 0:
            st.line_chart(
                filtered[["latency_ms"]].reset_index(drop=True),
                y="latency_ms",
                use_container_width=True,
            )
        else:
            st.caption("No latency data.")

    # ------------------------------------------------------------------
    # Export
    # ------------------------------------------------------------------
    st.divider()
    st.subheader("Export")

    export_cols = st.columns(3)

    with export_cols[0]:
        json_data = json.dumps(results, indent=2, default=str)
        st.download_button(
            "Download JSON",
            data=json_data,
            file_name="vozid_results.json",
            mime="application/json",
        )

    with export_cols[1]:
        buf = io.StringIO()
        writer = csv.DictWriter(buf, fieldnames=display_cols)
        writer.writeheader()
        for r in results:
            writer.writerow({k: r.get(k) for k in display_cols})
        st.download_button(
            "Download CSV",
            data=buf.getvalue(),
            file_name="vozid_results.csv",
            mime="text/csv",
        )

    with export_cols[2]:
        if st.button("Clear Results"):
            clear_results()
            st.rerun()
