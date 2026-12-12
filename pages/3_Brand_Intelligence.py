
import json
import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go

from config import PROCESSED_DIR

from modules.brand_voice import (
    get_available_brands,
    extract_brand_voice
)

from modules.brand_consistency import (
    analyze_brand_consistency,
    get_consistency_summary,
    export_consistency_report
)

st.set_page_config(
    page_title="Brand Intelligence | Spark Digi AI",
    page_icon="🎯",
    layout="wide"
)

st.title("🎯 Brand Intelligence")

st.caption(
    "AI-powered brand voice extraction, consistency "
    "scoring and off-brand content detection."
)

brands = get_available_brands()

if not brands:
    st.warning("Please ingest a dataset first.")
    st.stop()

brand = st.selectbox("Select Brand", brands)

col1, col2 = st.columns(2)

with col1:
    extract = st.button(
        "✨ Extract Brand Voice",
        use_container_width=True,
        type="primary"
    )

with col2:
    refresh = st.checkbox("Force refresh AI analysis")

try:
    if extract:
        with st.spinner("Extracting brand intelligence..."):
            profile = extract_brand_voice(
                brand,
                force=refresh
            )
        st.success("Brand voice extracted successfully!")
    else:
        from utils.database import get_brand_profile

        profile = get_brand_profile(brand)

except Exception as error:
    st.error(str(error))
    st.stop()

if not profile:
    st.info("Click Extract Brand Voice to continue.")
    st.stop()

tab1, tab2, tab3, tab4 = st.tabs([
    "🎯 Brand Profile",
    "🎨 Visual Identity",
    "📊 Consistency Analysis",
    "🧪 Evaluation"
])

# ==========================================
# TAB 1 - BRAND PROFILE
# ==========================================

with tab1:

    st.subheader("Brand Overview")

    c1, c2, c3 = st.columns(3)

    c1.metric(
        "Brand",
        profile.get("brand_name", brand)
    )

    c2.metric(
        "Posts Analyzed",
        profile.get("total_posts_analyzed", 0)
    )

    c3.metric(
        "Primary Tone",
        profile.get("primary_tone", "N/A")
    )

    st.info(
        profile.get("brand_voice_summary", "")
    )

    left, right = st.columns(2)

    with left:

        st.subheader("Brand Identity")
        st.write(profile.get("brand_identity", ""))

        st.subheader("Brand Personality")

        for item in profile.get("personality", []):
            st.write(f"• {item}")

        st.subheader("Core Values")

        for item in profile.get("core_values", []):
            st.write(f"• {item}")

        st.subheader("Target Audience")
        st.write(profile.get("target_audience", ""))

    with right:

        st.subheader("Writing Style")
        st.write(profile.get("writing_style", ""))

        st.subheader("Secondary Tones")

        for item in profile.get("secondary_tones", []):
            st.write(f"• {item}")

        st.subheader("Content Pillars")

        for item in profile.get("content_pillars", []):
            st.write(f"• {item}")

        st.subheader("Preferred Call to Action")

        for item in profile.get("preferred_cta", []):
            st.write(f"• {item}")

    st.divider()

    left, right = st.columns(2)

    with left:

        st.subheader("Preferred Vocabulary")

        for word in profile.get(
            "preferred_vocabulary", []
        ):
            st.success(word)

    with right:

        st.subheader("Vocabulary to Avoid")

        for word in profile.get(
            "avoid_vocabulary", []
        ):
            st.error(word)

    st.subheader("Messaging Guidelines")

    for index, guideline in enumerate(
        profile.get("messaging_guidelines", []),
        start=1
    ):
        st.write(f"{index}. {guideline}")

    st.download_button(
        "⬇ Download Brand Profile",
        data=json.dumps(profile, indent=4),
        file_name="brand_profile.json",
        mime="application/json"
    )

# ==========================================
# TAB 2 - VISUAL IDENTITY
# ==========================================

with tab2:

    st.subheader("Visual Brand Identity")

    st.write(
        profile.get("visual_identity", "")
    )

    st.subheader("Dominant Brand Colors")

    colors = profile.get("dominant_colors", [])

    if colors:

        palette = st.columns(len(colors))

        for column, color in zip(palette, colors):

            if isinstance(color, dict):
                hex_color = color.get(
                    "hex", "#808080"
                )
            else:
                hex_color = str(color)

            import re

            if not re.fullmatch(
                r"#[0-9a-fA-F]{6}", hex_color
            ):
                hex_color = "#808080"

            with column:

                st.markdown(
                    f"""
                    <div style="
                        background:{hex_color};
                        height:110px;
                        border-radius:12px;
                        border:1px solid #64748B;
                    "></div>
                    """,
                    unsafe_allow_html=True
                )

                st.code(hex_color)

    else:
        st.warning(
            "No cached visual color evidence available."
        )

    st.subheader("Analysis Evidence")

    coverage = profile.get(
        "analysis_coverage", {}
    )

    if coverage:
        st.json(coverage)

    st.caption(
        "Visual identity is based on available "
        "multimodal analysis evidence."
    )

# ==========================================
# TAB 3 - CONSISTENCY ANALYSIS
# ==========================================

with tab3:

    st.subheader("Brand Consistency Analysis")

    report_path = (
        PROCESSED_DIR
        / "brand_consistency_report.json"
    )

    if st.button(
        "🔍 Run Consistency Analysis",
        type="primary"
    ):

        try:
            with st.spinner("Analyzing brand consistency..."):

                results = analyze_brand_consistency(
                    brand
                )

                export_consistency_report(results)

            st.success("Analysis completed!")

        except Exception as error:
            st.error(str(error))

    if report_path.exists():

        with open(
            report_path,
            "r",
            encoding="utf-8"
        ) as file:
            report = json.load(file)

        results = [
            item for item in report["results"]
            if item.get("brand_name") == brand
        ]

        if results:

            summary = get_consistency_summary(results)

            df = pd.DataFrame(results)

            c1, c2, c3, c4, c5 = st.columns(5)

            c1.metric(
                "Total Posts",
                summary["total_posts"]
            )

            c2.metric(
                "Average Score",
                f"{summary['average_consistency']:.2f}"
            )

            c3.metric(
                "Consistent",
                summary["consistent"]
            )

            c4.metric(
                "Needs Improvement",
                summary["needs_improvement"]
            )

            c5.metric(
                "Inconsistent",
                summary["inconsistent"]
            )

            st.caption(
                "Average evidence coverage: "
                f"{summary.get('average_evidence_coverage', 0)}%"
            )

            color_map = {
                "Consistent": "#22C55E",
                "Needs Improvement": "#F59E0B",
                "Inconsistent": "#EF4444"
            }

            left, right = st.columns(2)

            with left:

                fig = px.pie(
                    df,
                    names="classification",
                    hole=0.55,
                    title="Consistency Distribution",
                    color="classification",
                    color_discrete_map=color_map
                )

                st.plotly_chart(
                    fig,
                    use_container_width=True
                )

            with right:

                fig = px.histogram(
                    df,
                    x="consistency_score",
                    color="classification",
                    nbins=20,
                    title="Consistency Score Distribution",
                    color_discrete_map=color_map
                )

                st.plotly_chart(
                    fig,
                    use_container_width=True
                )

            st.subheader("Platform-wise Consistency")

            platform_scores = (
                df.groupby("platform", as_index=False)
                ["consistency_score"].mean()
            )

            fig = px.bar(
                platform_scores,
                x="platform",
                y="consistency_score",
                color="platform",
                text_auto=".2f"
            )

            fig.update_yaxes(range=[0, 100])

            st.plotly_chart(
                fig,
                use_container_width=True
            )

            st.subheader("Post-Level Analysis")

            selected_status = st.selectbox(
                "Filter Classification",
                [
                    "All",
                    "Consistent",
                    "Needs Improvement",
                    "Inconsistent"
                ]
            )

            filtered = df.copy()

            if selected_status != "All":

                filtered = filtered[
                    filtered["classification"]
                    == selected_status
                ]

            filtered = filtered.sort_values(
                "consistency_score"
            )

            st.dataframe(
                filtered[[
                    "post_id",
                    "platform",
                    "caption",
                    "consistency_score",
                    "classification",
                    "evidence_coverage"
                ]],
                use_container_width=True,
                hide_index=True
            )

            st.subheader("Detailed Post Inspection")

            if not filtered.empty:

                selected_post = st.selectbox(
                    "Select Post",
                    filtered["post_id"].tolist()
                )

                post = filtered[
                    filtered["post_id"] == selected_post
                ].iloc[0]

                st.write(post["caption"])

                st.metric(
                    "Consistency Score",
                    post["consistency_score"]
                )

                st.write(
                    "**Classification:**",
                    post["classification"]
                )

                components = post["component_scores"]

                component_df = pd.DataFrame([
                    {
                        "Component": key.replace(
                            "_", " "
                        ).title(),
                        "Score": value
                    }
                    for key, value in components.items()
                    if value is not None
                ])

                if not component_df.empty:

                    fig = px.bar(
                        component_df,
                        x="Score",
                        y="Component",
                        orientation="h",
                        range_x=[0, 100],
                        color="Score",
                        color_continuous_scale="Viridis"
                    )

                    st.plotly_chart(
                        fig,
                        use_container_width=True
                    )

                st.subheader("Analysis Findings")

                for reason in post.get("reasons", []):
                    st.write(f"• {reason}")

            st.subheader("Export Reports")

            c1, c2 = st.columns(2)

            with c1:

                st.download_button(
                    "⬇ Download CSV",
                    df.to_csv(index=False),
                    file_name="brand_consistency.csv",
                    mime="text/csv"
                )

            with c2:

                st.download_button(
                    "⬇ Download JSON",
                    json.dumps({
                        "summary": summary,
                        "results": results
                    }, indent=4),
                    file_name="brand_consistency.json",
                    mime="application/json"
                )

        else:
            st.info(
                "Run consistency analysis for this brand."
            )

    else:
        st.info("Run consistency analysis to view results.")

# ==========================================
# TAB 4 - EVALUATION
# ==========================================

with tab4:

    st.subheader("Brand Consistency Evaluation")

    evaluation_path = (
        PROCESSED_DIR
        / "brand_consistency_evaluation.json"
    )

    if evaluation_path.exists():

        with open(
            evaluation_path,
            "r",
            encoding="utf-8"
        ) as file:
            evaluation = json.load(file)

        st.info(
            "Historical EcoBloom synthetic calibration "
            "dataset evaluation."
        )

        c1, c2, c3, c4 = st.columns(4)

        c1.metric(
            "Accuracy",
            f"{evaluation['accuracy']}%"
        )

        c2.metric(
            "Precision",
            f"{evaluation['precision']}%"
        )

        c3.metric(
            "Recall",
            f"{evaluation['recall']}%"
        )

        c4.metric(
            "F1 Score",
            f"{evaluation['f1_score']}%"
        )

        c1, c2 = st.columns(2)

        c1.metric(
            "ROC-AUC",
            evaluation["roc_auc"]
        )

        c2.metric(
            "Evaluated Posts",
            evaluation["total_posts"]
        )

        cm = evaluation["confusion_matrix"]

        matrix = [
            [
                cm["true_negative"],
                cm["false_positive"]
            ],
            [
                cm["false_negative"],
                cm["true_positive"]
            ]
        ]

        fig = go.Figure(
            data=go.Heatmap(
                z=matrix,
                x=[
                    "Not Inconsistent",
                    "Inconsistent"
                ],
                y=[
                    "Not Inconsistent",
                    "Inconsistent"
                ],
                text=matrix,
                texttemplate="%{text}",
                colorscale="Blues"
            )
        )

        fig.update_layout(
            title="Confusion Matrix",
            xaxis_title="Predicted Label",
            yaxis_title="Actual Label",
            height=450
        )

        fig.update_yaxes(autorange="reversed")

        st.plotly_chart(
            fig,
            use_container_width=True
        )

        st.subheader("Evaluation Limitations")

        for limitation in evaluation.get(
            "limitations", []
        ):
            st.write(f"• {limitation}")

        st.warning(
            "These metrics represent performance on "
            "the synthetic calibration dataset, not "
            "independent real-world test accuracy."
        )

        st.download_button(
            "⬇ Download Evaluation Report",
            json.dumps(evaluation, indent=4),
            file_name="brand_consistency_evaluation.json",
            mime="application/json"
        )

    else:

        st.info(
            "Run the evaluation script to generate metrics."
        )

        st.code(
            "python -m tests.evaluate_brand_consistency",
            language="bash"
        )

st.divider()

st.caption(
    "Spark Digi AI | Multimodal Brand Intelligence Platform"
)
