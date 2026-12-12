
import json

import streamlit as st
import pandas as pd
import plotly.express as px

from config import PROCESSED_DIR, CAMPAIGN_COUNT

from modules.brand_voice import get_available_brands

from modules.campaign_generator import (
    generate_campaigns,
    get_campaign_history,
    export_campaign_report
)

from utils.database import initialize_database


# ==========================================
# PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="Campaign Generator | Spark Digi AI",
    page_icon="🚀",
    layout="wide"
)

initialize_database()

st.title("🚀 AI Campaign Generator")

st.caption(
    "Generate brand-aligned social media campaigns "
    "powered by multimodal brand intelligence, "
    "historical analytics and Generative AI."
)

brands = get_available_brands()

if not brands:

    st.warning("Please ingest historical data first.")

    st.stop()


# ==========================================
# HELPER FUNCTIONS
# ==========================================

def show_chart(fig, key):

    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        margin=dict(l=15, r=15, t=50, b=15)
    )

    st.plotly_chart(
        fig,
        use_container_width=True,
        key=key
    )


def download_json(label, data, filename, key):

    st.download_button(
        label,
        data=json.dumps(
            data,
            indent=4,
            ensure_ascii=False,
            default=str
        ),
        file_name=filename,
        mime="application/json",
        key=key
    )


def format_percentage(value):

    if value is None:
        return "N/A"

    return f"{value:.2f}%"


def create_campaign_dataframe(report):

    rows = []

    for campaign in report["campaigns"]:

        originality = campaign[
            "originality_analysis"
        ]

        prediction = campaign[
            "performance_prediction"
        ]

        rows.append({
            "campaign_id": campaign["campaign_id"],
            "campaign_name": campaign["campaign_name"],
            "platform": campaign["platform"],
            "content_format": campaign["content_format"],
            "objective": campaign["objective"],
            "caption": campaign["caption"],
            "hashtags": " ".join(campaign["hashtags"]),
            "brand_alignment": campaign[
                "brand_alignment_score"
            ],
            "originality": originality[
                "originality_score"
            ],
            "similarity": originality[
                "maximum_similarity_percentage"
            ],
            "predicted_engagement": prediction.get(
                "predicted_engagement_rate"
            ),
            "recommended_day": prediction.get(
                "recommended_day", "N/A"
            ),
            "recommended_hour": prediction.get(
                "recommended_hour", "N/A"
            ),
            "similarity_status": originality[
                "originality_status"
            ]
        })

    return pd.DataFrame(rows)


def create_campaign_text(campaign):

    lines = [
        campaign["campaign_name"],
        "=" * 50,
        f"Platform: {campaign['platform']}",
        f"Format: {campaign['content_format']}",
        f"Objective: {campaign['objective']}",
        f"Audience: {campaign['target_audience']}",
        "",
        "CAMPAIGN CONCEPT",
        campaign["concept"],
        "",
        "CAPTION",
        campaign["caption"],
        "",
        "HOOKS",
        *campaign["hooks"],
        "",
        "HASHTAGS",
        " ".join(campaign["hashtags"]),
        "",
        "CALL TO ACTION",
        campaign["call_to_action"],
        "",
        "VISUAL CONCEPT",
        campaign["visual_concept"],
        "",
        "DESIGN GUIDELINES",
        *campaign["design_guidelines"],
        "",
        "VIDEO SCRIPT",
        campaign["video_script"],
        "",
        "STORYBOARD"
    ]

    for scene in campaign["storyboard"]:

        lines.extend([
            f"Scene {scene['scene_number']}",
            f"Duration: {scene['duration']}",
            f"Visual: {scene['visual']}",
            f"Narration: {scene['narration']}",
            f"On-screen text: {scene['on_screen_text']}",
            ""
        ])

    lines.extend([
        "SUCCESS METRICS",
        *campaign["success_metrics"],
        "",
        "HISTORICAL INSIGHT",
        campaign["historical_insight"],
        "",
        "BRAND ALIGNMENT",
        campaign["brand_alignment_reason"],
        "",
        "NOVELTY REASON",
        campaign["novelty_reason"],
        "",
        "ORIGINALITY ANALYSIS",
        json.dumps(
            campaign["originality_analysis"],
            indent=2
        ),
        "",
        "PERFORMANCE PREDICTION",
        json.dumps(
            campaign["performance_prediction"],
            indent=2
        )
    ])

    return "\n".join(lines)


# ==========================================
# BRAND SELECTION
# ==========================================

selected_brand = st.selectbox(
    "Select Brand",
    brands,
    key="campaign_brand"
)

st.caption(
    "EcoBloom demonstration data is synthetic. "
    "AI alignment scores and performance predictions "
    "are estimates."
)

st.divider()


# ==========================================
# GENERATION SECTION
# ==========================================

with st.expander(
    "✨ Generate New Campaign Collection",
    expanded=False
):

    st.write(
        f"Generate {CAMPAIGN_COUNT} distinct campaign "
        "concepts using the selected brand's historical "
        "content and extracted brand voice."
    )

    objective = st.selectbox(
        "Campaign Objective",
        [
            "Increase Brand Awareness",
            "Increase Engagement",
            "Increase Brand Awareness and Engagement",
            "Generate Leads",
            "Promote Products",
            "Build Community",
            "Educate Target Audience"
        ],
        index=2,
        key="campaign_objective"
    )

    theme = st.text_input(
        "Campaign Theme",
        value="Sustainable Living and Zero-Waste Lifestyle",
        key="campaign_theme"
    )

    instructions = st.text_area(
        "Additional Instructions",
        value=(
            "Create practical, educational, interactive "
            "and community-focused campaign ideas."
        ),
        height=120,
        key="campaign_instructions"
    )

    st.info(
        "Generating a new collection requires Gemini API "
        "access. Existing collections can be viewed without "
        "additional API requests."
    )

    if st.button(
        "🚀 Generate 10 Campaign Concepts",
        type="primary",
        use_container_width=True,
        key="generate_campaign_collection"
    ):

        if not theme.strip():

            st.warning("Please enter a campaign theme.")

        else:

            try:

                with st.spinner(
                    "Generating and analyzing 10 campaigns. "
                    "This may take a few minutes..."
                ):

                    report = generate_campaigns(
                        brand_name=selected_brand,
                        objective=objective,
                        campaign_theme=theme,
                        additional_instructions=instructions
                    )

                    output_path = export_campaign_report(
                        report
                    )

                st.session_state[
                    "campaign_generation_message"
                ] = (
                    f"Collection {report['collection_id']} "
                    f"generated successfully. "
                    f"Report saved to {output_path.name}."
                )

                st.session_state[
                    "active_campaign_collection"
                ] = report["collection_id"]

                st.rerun()

            except Exception as error:

                message = str(error)

                if (
                    "503" in message
                    or "UNAVAILABLE" in message
                ):

                    st.error(
                        "Gemini is temporarily unavailable. "
                        "Please retry after a few minutes."
                    )

                elif (
                    "429" in message
                    or "RESOURCE_EXHAUSTED" in message
                ):

                    st.error(
                        "Gemini API quota has been reached. "
                        "You can continue viewing saved campaigns."
                    )

                else:

                    st.error(
                        f"Campaign generation failed: {error}"
                    )


message = st.session_state.pop(
    "campaign_generation_message",
    None
)

if message:

    st.success(message)


# ==========================================
# LOAD EXISTING CAMPAIGN COLLECTIONS
# ==========================================

history = get_campaign_history(
    brand_name=selected_brand
)

if not history:

    st.info(
        "No saved campaign collections found. "
        "Generate a new collection using the section above."
    )

    st.stop()


collection_map = {
    item["collection_id"]: item
    for item in history
}

collection_ids = list(collection_map.keys())

active_id = st.session_state.get(
    "active_campaign_collection"
)

if active_id not in collection_ids:

    st.session_state[
        "active_campaign_collection"
    ] = collection_ids[0]


selected_collection_id = st.selectbox(
    "Select Campaign Collection",
    collection_ids,
    format_func=lambda collection_id: (
        f"Collection #{collection_id} — "
        f"{collection_map[collection_id]['campaign_theme']}"
    ),
    key="active_campaign_collection"
)

report = collection_map[selected_collection_id]

campaigns = report["campaigns"]

summary = report["summary"]

campaign_df = create_campaign_dataframe(
    report
)

st.success(
    f"Loaded collection #{selected_collection_id} "
    f"with {len(campaigns)} campaign concepts."
)


# ==========================================
# DASHBOARD TABS
# ==========================================

tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs([
    "📊 Campaign Overview",
    "🎨 Campaign Explorer",
    "🎬 Video Storyboards",
    "📈 Performance & Originality",
    "📚 Campaign History",
    "🧪 Evaluation & Export"
])


# ==========================================
# TAB 1 - CAMPAIGN OVERVIEW
# ==========================================

with tab1:

    st.subheader("Campaign Collection Overview")

    c1, c2, c3, c4 = st.columns(4)

    c1.metric(
        "Total Campaigns",
        summary["total_campaigns"]
    )

    c2.metric(
        "Historical Posts",
        report["historical_posts_analyzed"]
    )

    c3.metric(
        "AI Brand Alignment",
        format_percentage(
            summary["average_brand_alignment"]
        )
    )

    c4.metric(
        "Lexical Originality",
        format_percentage(
            summary["average_originality"]
        )
    )

    c1, c2, c3 = st.columns(3)

    c1.metric(
        "Average Predicted Engagement",
        format_percentage(
            summary["average_predicted_engagement"]
        )
    )

    c2.metric(
        "Successful Predictions",
        summary["successful_predictions"]
    )

    c3.metric(
        "Similarity Review Required",
        summary[
            "campaigns_requiring_similarity_review"
        ]
    )

    st.divider()

    st.subheader("Campaign Strategy")

    st.write(
        report["campaign_strategy"]
    )

    st.write(
        "**Campaign Theme:**",
        report["campaign_theme"]
    )

    st.write(
        "**Objective:**",
        report["objective"]
    )

    st.write(
        "**Generated At:**",
        report["generated_at"]
    )

    left, right = st.columns(2)

    with left:

        platform_df = pd.DataFrame(
            list(
                summary[
                    "platform_distribution"
                ].items()
            ),
            columns=["Platform", "Campaigns"]
        )

        fig = px.pie(
            platform_df,
            names="Platform",
            values="Campaigns",
            hole=0.45,
            title="Platform Distribution"
        )

        show_chart(
            fig,
            "campaign_platform_distribution"
        )

    with right:

        format_df = pd.DataFrame(
            list(
                summary[
                    "format_distribution"
                ].items()
            ),
            columns=["Format", "Campaigns"]
        )

        fig = px.pie(
            format_df,
            names="Format",
            values="Campaigns",
            hole=0.45,
            title="Content Format Distribution"
        )

        show_chart(
            fig,
            "campaign_format_distribution"
        )

    st.subheader("Generated Campaign Concepts")

    st.dataframe(
        campaign_df[[
            "campaign_id",
            "campaign_name",
            "platform",
            "content_format",
            "brand_alignment",
            "originality",
            "predicted_engagement"
        ]],
        hide_index=True,
        use_container_width=True
    )

    st.download_button(
        "⬇ Download Campaign Summary CSV",
        data=campaign_df.to_csv(index=False),
        file_name="campaign_summary.csv",
        mime="text/csv",
        key="campaign_summary_csv"
    )


# ==========================================
# TAB 2 - CAMPAIGN EXPLORER
# ==========================================

with tab2:

    st.subheader("🎨 Explore Generated Campaigns")

    left, right = st.columns(2)

    with left:

        platform_filter = st.selectbox(
            "Filter Platform",
            [
                "All",
                "Instagram",
                "Facebook",
                "LinkedIn"
            ],
            key="campaign_platform_filter"
        )

    with right:

        format_filter = st.selectbox(
            "Filter Content Format",
            ["All", "Image", "Carousel", "Video"],
            key="campaign_format_filter"
        )

    filtered_campaigns = [
        item
        for item in campaigns
        if (
            platform_filter == "All"
            or item["platform"] == platform_filter
        )
        and (
            format_filter == "All"
            or item["content_format"] == format_filter
        )
    ]

    if not filtered_campaigns:

        st.info("No campaigns match these filters.")

    else:

        selected_campaign = st.selectbox(
            "Select Campaign",
            filtered_campaigns,
            format_func=lambda item: (
                f"{item['campaign_id']} — "
                f"{item['campaign_name']}"
            ),
            key="campaign_explorer_selection"
        )

        campaign = selected_campaign

        st.header(
            campaign["campaign_name"]
        )

        c1, c2, c3 = st.columns(3)

        c1.metric(
            "Platform",
            campaign["platform"]
        )

        c2.metric(
            "Content Format",
            campaign["content_format"]
        )

        c3.metric(
            "AI Brand Alignment",
            format_percentage(
                campaign["brand_alignment_score"]
            )
        )

        st.subheader("Campaign Concept")

        st.write(campaign["concept"])

        st.write(
            "**Objective:**",
            campaign["objective"]
        )

        st.write(
            "**Target Audience:**",
            campaign["target_audience"]
        )

        st.write(
            "**Content Pillar:**",
            campaign["content_pillar"]
        )

        st.subheader("Generated Caption")

        st.code(
            campaign["caption"],
            language=None
        )

        st.subheader("Attention-Grabbing Hooks")

        for hook in campaign["hooks"]:

            st.write(f"• {hook}")

        st.subheader("Recommended Hashtags")

        st.code(
            " ".join(campaign["hashtags"]),
            language=None
        )

        st.subheader("Call to Action")

        st.info(
            campaign["call_to_action"]
        )

        st.subheader("Visual Concept")

        st.write(
            campaign["visual_concept"]
        )

        st.subheader("Design Guidelines")

        for guideline in campaign[
            "design_guidelines"
        ]:

            st.write(f"• {guideline}")

        with st.expander(
            "Brand Alignment Explanation"
        ):

            st.write(
                campaign["brand_alignment_reason"]
            )

        with st.expander(
            "Creative Novelty Explanation"
        ):

            st.write(
                campaign["novelty_reason"]
            )

        with st.expander(
            "Historical Performance Insight"
        ):

            st.write(
                campaign["historical_insight"]
            )

        with st.expander(
            "Campaign Success Metrics"
        ):

            for metric in campaign["success_metrics"]:

                st.write(f"• {metric}")

        historical_hashtags = campaign.get(
            "historical_hashtag_recommendations",
            []
        )

        if historical_hashtags:

            with st.expander(
                "Historical Hashtag Recommendations"
            ):

                hashtag_df = pd.DataFrame(
                    historical_hashtags
                )

                st.dataframe(
                    hashtag_df[[
                        "hashtag",
                        "recommendation_score",
                        "average_engagement",
                        "usage_count"
                    ]],
                    hide_index=True,
                    use_container_width=True
                )

        c1, c2 = st.columns(2)

        with c1:

            st.download_button(
                "⬇ Download Campaign Text",
                data=create_campaign_text(campaign),
                file_name=(
                    f"{campaign['campaign_id']}.txt"
                ),
                mime="text/plain",
                key="individual_campaign_text"
            )

        with c2:

            download_json(
                "⬇ Download Campaign JSON",
                campaign,
                f"{campaign['campaign_id']}.json",
                "individual_campaign_json"
            )


# ==========================================
# TAB 3 - VIDEO STORYBOARDS
# ==========================================

with tab3:

    st.subheader("🎬 Video Campaign Storyboards")

    video_campaigns = [
        item
        for item in campaigns
        if item["content_format"] == "Video"
    ]

    st.metric(
        "Video Campaign Concepts",
        len(video_campaigns)
    )

    if not video_campaigns:

        st.info("No video campaigns available.")

    else:

        selected_video = st.selectbox(
            "Select Video Campaign",
            video_campaigns,
            format_func=lambda item: (
                item["campaign_name"]
            ),
            key="video_campaign_selection"
        )

        st.header(
            selected_video["campaign_name"]
        )

        st.write(
            "**Platform:**",
            selected_video["platform"]
        )

        st.subheader("Complete Video Script")

        st.write(
            selected_video["video_script"]
        )

        st.subheader("Scene-by-Scene Storyboard")

        for scene in selected_video["storyboard"]:

            with st.container(border=True):

                left, right = st.columns([3, 1])

                with left:

                    st.markdown(
                        f"### Scene {scene['scene_number']}"
                    )

                with right:

                    st.metric(
                        "Duration",
                        scene["duration"]
                    )

                st.write(
                    "**Visual:**",
                    scene["visual"]
                )

                st.write(
                    "**Narration:**",
                    scene["narration"]
                )

                st.write(
                    "**On-Screen Text:**",
                    scene["on_screen_text"]
                )

        download_json(
            "⬇ Download Video Storyboard",
            {
                "campaign_name":
                    selected_video["campaign_name"],
                "video_script":
                    selected_video["video_script"],
                "storyboard":
                    selected_video["storyboard"]
            },
            f"{selected_video['campaign_id']}_storyboard.json",
            "video_storyboard_download"
        )

    st.caption(
        "Video outputs are scripts and storyboard "
        "descriptions, not rendered video files."
    )


# ==========================================
# TAB 4 - PERFORMANCE AND ORIGINALITY
# ==========================================

with tab4:

    st.subheader("📈 Campaign Performance Intelligence")

    prediction_df = campaign_df.dropna(
        subset=["predicted_engagement"]
    )

    if not prediction_df.empty:

        fig = px.bar(
            prediction_df.sort_values(
                "predicted_engagement"
            ),
            x="predicted_engagement",
            y="campaign_name",
            orientation="h",
            color="platform",
            text="predicted_engagement",
            title="Predicted Campaign Engagement",
            labels={
                "predicted_engagement":
                    "Predicted Engagement (%)",
                "campaign_name": "Campaign"
            }
        )

        fig.update_layout(height=500)

        show_chart(
            fig,
            "campaign_engagement_predictions"
        )

        best_prediction = prediction_df.loc[
            prediction_df[
                "predicted_engagement"
            ].idxmax()
        ]

        st.info(
            "Highest predicted engagement: "
            f"{best_prediction['campaign_name']} — "
            f"{best_prediction['predicted_engagement']:.2f}%"
        )

    else:

        st.info(
            "No successful engagement predictions available."
        )

    st.subheader("Brand Alignment Comparison")

    fig = px.bar(
        campaign_df.sort_values(
            "brand_alignment"
        ),
        x="brand_alignment",
        y="campaign_name",
        orientation="h",
        color="platform",
        text="brand_alignment",
        title="AI-Estimated Brand Alignment",
        labels={
            "brand_alignment": "Alignment Score (%)",
            "campaign_name": "Campaign"
        }
    )

    fig.update_layout(height=500)

    fig.update_xaxes(range=[0, 105])

    show_chart(
        fig,
        "campaign_alignment_chart"
    )

    st.subheader("Originality and Similarity Analysis")

    fig = px.bar(
        campaign_df.sort_values("originality"),
        x="originality",
        y="campaign_name",
        orientation="h",
        color="originality",
        text="originality",
        title="Lexical Originality Scores",
        color_continuous_scale="Viridis",
        labels={
            "originality": "Originality Score (%)",
            "campaign_name": "Campaign"
        }
    )

    fig.update_layout(height=500)

    fig.update_xaxes(range=[0, 105])

    show_chart(
        fig,
        "campaign_originality_chart"
    )

    if summary[
        "campaigns_requiring_similarity_review"
    ] == 0:

        st.success(
            "No campaigns exceeded the configured "
            "similarity review threshold."
        )

    else:

        st.warning(
            f"{summary['campaigns_requiring_similarity_review']} "
            "campaigns require similarity review."
        )

    st.subheader("Publishing Recommendations")

    st.dataframe(
        campaign_df[[
            "campaign_name",
            "platform",
            "content_format",
            "recommended_day",
            "recommended_hour",
            "predicted_engagement",
            "similarity_status"
        ]],
        hide_index=True,
        use_container_width=True
    )

    st.subheader("Detailed Similarity Inspection")

    inspected_campaign = st.selectbox(
        "Inspect Campaign Originality",
        campaigns,
        format_func=lambda item: (
            item["campaign_name"]
        ),
        key="inspect_campaign_originality"
    )

    originality = inspected_campaign[
        "originality_analysis"
    ]

    c1, c2, c3 = st.columns(3)

    c1.metric(
        "Historical Similarity",
        format_percentage(
            originality[
                "historical_similarity_percentage"
            ]
        )
    )

    c2.metric(
        "Collection Similarity",
        format_percentage(
            originality[
                "internal_similarity_percentage"
            ]
        )
    )

    c3.metric(
        "References Checked",
        originality[
            "historical_references_checked"
        ]
    )

    with st.expander(
        "Closest Historical Content Matches"
    ):

        matches = originality.get(
            "historical_matches",
            []
        )

        if matches:

            for match in matches:

                st.markdown(
                    f"**{match.get('reference_id', 'Unknown')}**"
                )

                st.write(
                    match.get("caption", "")
                )

                st.write(
                    "Lexical similarity:",
                    format_percentage(
                        float(
                            match.get(
                                "text_similarity", 0
                            )
                        ) * 100
                    )
                )

                st.divider()

        else:

            st.info("No historical matches available.")

    st.caption(
        "Originality is a lexical similarity estimate. "
        "Low similarity does not establish independent "
        "creative novelty. Engagement predictions are "
        "not guaranteed outcomes."
    )


# ==========================================
# TAB 5 - CAMPAIGN HISTORY
# ==========================================

with tab5:

    st.subheader("📚 Saved Campaign Collections")

    history_rows = []

    for item in history:

        item_summary = item["summary"]

        history_rows.append({
            "collection_id": item["collection_id"],
            "theme": item["campaign_theme"],
            "objective": item["objective"],
            "total_campaigns": item["total_campaigns"],
            "brand_alignment": item_summary[
                "average_brand_alignment"
            ],
            "originality": item_summary[
                "average_originality"
            ],
            "predicted_engagement": item_summary[
                "average_predicted_engagement"
            ],
            "generated_at": item["generated_at"]
        })

    history_df = pd.DataFrame(
        history_rows
    )

    c1, c2 = st.columns(2)

    c1.metric(
        "Saved Collections",
        len(history)
    )

    c2.metric(
        "Total Generated Campaigns",
        int(
            history_df[
                "total_campaigns"
            ].sum()
        )
    )

    st.dataframe(
        history_df,
        hide_index=True,
        use_container_width=True
    )

    history_id = st.selectbox(
        "Inspect Saved Collection",
        collection_ids,
        key="inspect_saved_collection"
    )

    saved_report = collection_map[
        history_id
    ]

    st.write(
        "**Campaign Theme:**",
        saved_report["campaign_theme"]
    )

    st.write(
        "**Strategy:**",
        saved_report["campaign_strategy"]
    )

    download_json(
        "⬇ Download Saved Collection",
        saved_report,
        f"campaign_collection_{history_id}.json",
        "saved_collection_download"
    )

    st.download_button(
        "⬇ Download Collection History CSV",
        data=history_df.to_csv(index=False),
        file_name="campaign_history.csv",
        mime="text/csv",
        key="campaign_history_csv"
    )


# ==========================================
# TAB 6 - EVALUATION AND EXPORT
# ==========================================

with tab6:

    st.subheader("🧪 Campaign Evaluation")

    evaluation_path = (
        PROCESSED_DIR
        / "campaign_evaluation.json"
    )

    if evaluation_path.exists():

        evaluation = json.loads(
            evaluation_path.read_text(
                encoding="utf-8"
            )
        )

        if (
            evaluation["collection_id"]
            == selected_collection_id
            and evaluation["brand_name"]
            == selected_brand
        ):

            c1, c2, c3, c4 = st.columns(4)

            c1.metric(
                "Total Tests",
                evaluation["total_tests"]
            )

            c2.metric(
                "Passed",
                evaluation["passed"]
            )

            c3.metric(
                "Failed",
                evaluation["failed"]
            )

            c4.metric(
                "Test Pass Rate",
                f"{evaluation['test_pass_rate']}%"
            )

            st.progress(
                evaluation["test_pass_rate"] / 100
            )

            if evaluation["failed"] == 0:

                st.success(
                    "All functional validation checks passed."
                )

            else:

                st.warning(
                    "Some validation checks require review."
                )

            st.dataframe(
                pd.DataFrame(
                    evaluation["results"]
                ),
                hide_index=True,
                use_container_width=True
            )

            download_json(
                "⬇ Download Evaluation Report",
                evaluation,
                "campaign_evaluation.json",
                "campaign_evaluation_download"
            )

        else:

            st.info(
                "The saved evaluation belongs to a "
                "different campaign collection."
            )

    else:

        st.info(
            "Run the campaign evaluation module "
            "to generate a testing report."
        )

    st.divider()

    st.subheader("Export Complete Campaign Collection")

    c1, c2 = st.columns(2)

    with c1:

        download_json(
            "⬇ Download Complete JSON Report",
            report,
            f"campaign_collection_{selected_collection_id}.json",
            "complete_campaign_json"
        )

    with c2:

        st.download_button(
            "⬇ Download Complete Campaign CSV",
            data=campaign_df.to_csv(index=False),
            file_name="complete_campaign_collection.csv",
            mime="text/csv",
            key="complete_campaign_csv"
        )

    complete_text = "\n\n".join(
        create_campaign_text(campaign)
        for campaign in campaigns
    )

    st.download_button(
        "⬇ Download All Campaigns as Text",
        data=complete_text,
        file_name="complete_campaign_collection.txt",
        mime="text/plain",
        key="complete_campaign_text"
    )

    if st.button(
        "Save Collection Report to Project Folder",
        key="save_campaign_report"
    ):

        try:

            path = export_campaign_report(
                report
            )

            st.success(
                f"Report saved: {path}"
            )

        except Exception as error:

            st.error(str(error))

    st.subheader("Evaluation Limitations")

    for limitation in report.get(
        "limitations", []
    ):

        st.write(f"• {limitation}")

    st.caption(
        "Functional test success does not establish "
        "real-world campaign effectiveness."
    )


# ==========================================
# FOOTER
# ==========================================

st.divider()

st.caption(
    "Spark Digi AI | Campaign Intelligence | "
    "Gemini AI + TF-IDF + Random Forest + SQLite"
)
