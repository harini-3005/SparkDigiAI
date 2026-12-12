
import json

import streamlit as st
import pandas as pd
import plotly.express as px

from modules.ingestion import get_all_posts

from modules.text_analysis import (
    analyze_post,
    analyze_hashtag_frequency
)

from modules.image_analysis import (
    analyze_post_image,
    resolve_image_path
)

from modules.video_analysis import (
    analyze_post_video,
    resolve_video_path,
    extract_keyframes
)

from modules.multimodal_analysis import (
    batch_analyze_posts,
    get_analysis_coverage
)

from utils.database import get_analysis


st.set_page_config(
    page_title="Multimodal Analysis | Spark Digi AI",
    page_icon="🔍",
    layout="wide"
)

st.title("🔍 Multimodal AI Analysis")

st.caption(
    "Analyze captions, images and videos "
    "using NLP, computer vision and Gemini AI."
)

df = get_all_posts()

if df.empty:
    st.warning("Please import historical posts first.")
    st.stop()


# ==========================================
# ANALYSIS COVERAGE
# ==========================================

st.subheader("Analysis Coverage")

coverage = get_analysis_coverage()

columns = st.columns(3)

for column, kind in zip(
    columns, ["text", "image", "video"]
):

    info = coverage[kind]

    with column:

        st.metric(
            f"{kind.title()} Analysis",
            f"{info['completed']}/{info['total']}"
        )

        st.progress(
            info["percentage"] / 100
        )

        st.caption(
            f"{info['percentage']:.1f}% completed"
        )

st.divider()


# ==========================================
# TABS
# ==========================================

single_tab, batch_tab, hashtag_tab = st.tabs([
    "Individual Post Analysis",
    "Batch Analysis",
    "Hashtag Intelligence"
])


def display_list(title, items):

    st.markdown(f"**{title}**")

    if items:
        for item in items:
            st.write(f"• {item}")
    else:
        st.caption("None detected")


def download_result(result, filename):

    st.download_button(
        "Download Analysis JSON",
        data=json.dumps(
            result,
            indent=4,
            ensure_ascii=False
        ),
        file_name=filename,
        mime="application/json",
        key=filename
    )


# ==========================================
# INDIVIDUAL POST ANALYSIS
# ==========================================

with single_tab:

    st.subheader("Select Historical Post")

    platform = st.selectbox(
        "Filter by Platform",
        ["All"] + sorted(
            df["platform"].unique().tolist()
        )
    )

    filtered = df.copy()

    if platform != "All":
        filtered = filtered[
            filtered["platform"] == platform
        ]

    post_id = st.selectbox(
        "Select Post",
        filtered["post_id"].tolist()
    )

    post = filtered[
        filtered["post_id"] == post_id
    ].iloc[0]

    left, right = st.columns([1, 2])

    with left:

        if post["image_path"]:

            try:
                image_path = resolve_image_path(
                    post["image_path"]
                )

                st.image(
                    str(image_path),
                    use_container_width=True
                )

            except Exception as e:
                st.warning(str(e))

    with right:

        st.markdown(f"### {post_id}")

        st.write(
            f"**Brand:** {post['brand_name']}"
        )

        st.write(
            f"**Platform:** {post['platform']}"
        )

        st.write(
            f"**Format:** {post['content_format']}"
        )

        st.markdown("**Caption**")
        st.write(post["caption"])

        st.markdown("**Hashtags**")
        st.write(post["hashtags"])

        a, b, c = st.columns(3)

        a.metric("Likes", int(post["likes"]))
        b.metric("Reach", int(post["reach"]))

        c.metric(
            "Engagement",
            f"{post['engagement_rate']:.2f}%"
        )

    st.divider()

    force = st.checkbox(
        "Re-analyze using Gemini API",
        help="Ignores previously cached results."
    )

    text_tab, image_tab, video_tab = st.tabs([
        "📝 Text Analysis",
        "🖼️ Image Analysis",
        "🎬 Video Analysis"
    ])


    # ======================================
    # TEXT ANALYSIS
    # ======================================

    with text_tab:

        if st.button(
            "Analyze Caption",
            type="primary"
        ):

            try:
                with st.spinner(
                    "Analyzing caption..."
                ):
                    analyze_post(
                        post_id,
                        force=force
                    )

                st.rerun()

            except Exception as e:
                st.error(str(e))

        result = get_analysis(post_id, "text")

        if result:

            c1, c2, c3 = st.columns(3)

            c1.metric(
                "Sentiment",
                result["sentiment"]
            )

            c2.metric(
                "Audience Relevance",
                f"{result['audience_relevance']:.0f}%"
            )

            c3.metric(
                "Hashtag Relevance",
                f"{result['hashtag_relevance']:.0f}%"
            )

            st.write(f"**Tone:** {result['tone']}")

            st.write(
                f"**Writing Style:** "
                f"{result['writing_style']}"
            )

            st.write(
                f"**Key Message:** "
                f"{result['key_message']}"
            )

            st.write(
                f"**Target Audience:** "
                f"{result['target_audience']}"
            )

            st.write(
                f"**Call to Action:** "
                f"{result['call_to_action']}"
            )

            st.write(
                f"**Promotional Intensity:** "
                f"{result['promotional_intensity']}"
            )

            display_list("Themes", result["themes"])
            display_list("Keywords", result["keywords"])
            display_list("Strengths", result["strengths"])
            display_list("Weaknesses", result["weaknesses"])

            display_list(
                "Recommendations",
                result["recommendations"]
            )

            with st.expander("Text Statistics"):
                st.json(result["statistics"])

            download_result(
                result,
                f"{post_id}_text.json"
            )

        else:
            st.info("Click Analyze Caption to begin.")


    # ======================================
    # IMAGE ANALYSIS
    # ======================================

    with image_tab:

        if not post["image_path"]:

            st.info("No image available for this post.")

        else:

            if st.button(
                "Analyze Image",
                type="primary"
            ):

                try:

                    with st.spinner(
                        "Analyzing image..."
                    ):
                        analyze_post_image(
                            post_id,
                            force=force
                        )

                    st.rerun()

                except Exception as e:
                    st.error(str(e))

            result = get_analysis(post_id, "image")

            if result:

                stats = result["statistics"]

                c1, c2, c3 = st.columns(3)

                c1.metric(
                    "Visual Quality",
                    f"{result['visual_quality_score']:.0f}/100"
                )

                c2.metric(
                    "Brightness",
                    f"{stats['brightness']:.1f}%"
                )

                c3.metric(
                    "Resolution",
                    f"{stats['width']} × {stats['height']}"
                )

                st.subheader("Dominant Colour Palette")

                colors = result["dominant_colors"]

                palette_columns = st.columns(
                    len(colors)
                )

                for column, color in zip(
                    palette_columns, colors
                ):

                    with column:

                        hex_code = color["hex"]

                        st.markdown(
                            f"""
                            <div style="
                                background-color:{hex_code};
                                height:90px;
                                border-radius:10px;
                                border:1px solid #64748B;
                            "></div>
                            """,
                            unsafe_allow_html=True
                        )

                        st.code(hex_code)

                        st.caption(
                            f"{color['percentage']}%"
                        )

                st.write(
                    f"**Description:** "
                    f"{result['description']}"
                )

                st.write(
                    f"**Design Style:** "
                    f"{result['design_style']}"
                )

                st.write(
                    f"**Visual Tone:** "
                    f"{result['visual_tone']}"
                )

                st.write(
                    f"**Composition:** "
                    f"{result['composition']}"
                )

                display_list(
                    "Detected Objects",
                    result["objects"]
                )

                display_list(
                    "Visual Themes",
                    result["visual_themes"]
                )

                display_list(
                    "Brand Elements",
                    result["brand_elements"]
                )

                display_list(
                    "Visible Text",
                    result["visible_text"]
                )

                display_list(
                    "Strengths",
                    result["strengths"]
                )

                display_list(
                    "Weaknesses",
                    result["weaknesses"]
                )

                display_list(
                    "Recommendations",
                    result["recommendations"]
                )

                with st.expander("Image Statistics"):
                    st.json(stats)

                download_result(
                    result,
                    f"{post_id}_image.json"
                )

            else:
                st.info("Click Analyze Image to begin.")


    # ======================================
    # VIDEO ANALYSIS
    # ======================================

    with video_tab:

        if not post["video_path"]:

            st.info(
                "This post does not contain a video. "
                "Select a video post."
            )

        else:

            try:

                video_path = resolve_video_path(
                    post["video_path"]
                )

                st.video(str(video_path))

                if st.button(
                    "Analyze Video",
                    type="primary"
                ):

                    with st.spinner(
                        "Analyzing video..."
                    ):

                        analyze_post_video(
                            post_id,
                            force=force
                        )

                    st.rerun()

                result = get_analysis(
                    post_id, "video"
                )

                if result:

                    metadata = result["metadata"]

                    c1, c2, c3, c4 = st.columns(4)

                    c1.metric(
                        "Duration",
                        f"{metadata['duration_seconds']}s"
                    )

                    c2.metric(
                        "FPS",
                        metadata["fps"]
                    )

                    c3.metric(
                        "Hook Score",
                        f"{result['hook_score']:.0f}/100"
                    )

                    c4.metric(
                        "Engagement Potential",
                        f"{result['engagement_potential']:.0f}/100"
                    )

                    st.subheader("Extracted Keyframes")

                    frames = extract_keyframes(
                        video_path,
                        count=5
                    )

                    if frames:

                        frame_columns = st.columns(
                            len(frames)
                        )

                        for column, frame in zip(
                            frame_columns, frames
                        ):

                            with column:

                                st.image(
                                    frame["image"],
                                    caption=(
                                        f"{frame['timestamp']}s"
                                    ),
                                    use_container_width=True
                                )

                    st.write(
                        f"**Description:** "
                        f"{result['description']}"
                    )

                    st.write(
                        f"**Video Theme:** "
                        f"{result['video_theme']}"
                    )

                    st.write(
                        f"**Opening Hook:** "
                        f"{result['opening_hook']}"
                    )

                    st.write(
                        f"**Storytelling Style:** "
                        f"{result['storytelling_style']}"
                    )

                    st.write(
                        f"**Pacing:** "
                        f"{result['pacing']}"
                    )

                    st.write(
                        f"**Motion Intensity:** "
                        f"{result['motion_analysis']['motion_intensity']}"
                    )

                    st.write(
                        f"**Target Audience:** "
                        f"{result['target_audience']}"
                    )

                    st.write(
                        f"**Call to Action:** "
                        f"{result['call_to_action']}"
                    )

                    display_list(
                        "Detected Objects",
                        result["objects"]
                    )

                    display_list(
                        "Brand Elements",
                        result["brand_elements"]
                    )

                    display_list(
                        "Strengths",
                        result["strengths"]
                    )

                    display_list(
                        "Weaknesses",
                        result["weaknesses"]
                    )

                    display_list(
                        "Recommendations",
                        result["recommendations"]
                    )

                    with st.expander("Video Metadata"):
                        st.json(metadata)

                    with st.expander("Motion Analysis"):
                        st.json(
                            result["motion_analysis"]
                        )

                    download_result(
                        result,
                        f"{post_id}_video.json"
                    )

            except Exception as e:
                st.error(str(e))


# ==========================================
# BATCH ANALYSIS
# ==========================================

with batch_tab:

    st.subheader("Batch Multimodal Analysis")

    st.write(
        "Automatically analyze multiple historical "
        "posts and save results to SQLite."
    )

    st.warning(
        "Large batches may consume significant "
        "Gemini API quota."
    )

    limit = st.select_slider(
        "Number of Posts",
        options=[5, 10, 20, 50, 100],
        value=5
    )

    delay = st.slider(
        "Delay Between API Requests (seconds)",
        min_value=1,
        max_value=15,
        value=3
    )

    if st.button(
        "Start Batch Analysis",
        type="primary"
    ):

        progress = st.progress(0)
        status = st.empty()

        def update_progress(index, total, result):

            progress.progress(index / total)

            status.write(
                f"Processed {index}/{total}: "
                f"{result['post_id']} — "
                f"{result['status']}"
            )

        try:

            output = batch_analyze_posts(
                limit=limit,
                delay=delay,
                progress_callback=update_progress
            )

            st.session_state["batch_output"] = output

            st.rerun()

        except Exception as e:
            st.error(str(e))

    output = st.session_state.get("batch_output")

    if output:

        summary = output["summary"]

        c1, c2, c3 = st.columns(3)

        c1.metric("Completed", summary["completed"])
        c2.metric("Partial", summary["partial"])
        c3.metric("Failed", summary["failed"])

        if summary["quota_limited"]:
            st.warning(
                "API quota reached. "
                "Completed results have been saved."
            )
        elif summary["partial"] or summary["failed"]:
            st.warning(
                "Batch finished with analysis errors."
            )
        else:
            st.success("Batch analysis completed.")

        result_table = pd.DataFrame([
            {
                "Post ID": item["post_id"],
                "Platform": item["platform"],
                "Format": item["content_format"],
                "Status": item["status"],
                "Errors": len(item["errors"])
            }
            for item in output["results"]
        ])

        st.dataframe(
            result_table,
            use_container_width=True,
            hide_index=True
        )

        download_result(
            output,
            "multimodal_batch_results.json"
        )


# ==========================================
# HASHTAG INTELLIGENCE
# ==========================================

with hashtag_tab:

    st.subheader("Hashtag Frequency Analysis")

    hashtag_data = analyze_hashtag_frequency()

    if hashtag_data:

        hashtag_df = pd.DataFrame(hashtag_data)

        fig = px.bar(
            hashtag_df.head(15),
            x="frequency",
            y="hashtag",
            orientation="h",
            color="frequency",
            color_continuous_scale="Purples",
            labels={
                "frequency": "Frequency",
                "hashtag": "Hashtag"
            }
        )

        fig.update_layout(
            yaxis={
                "categoryorder": "total ascending"
            }
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

        st.dataframe(
            hashtag_df,
            use_container_width=True,
            hide_index=True
        )

        st.download_button(
            "Download Hashtag Report",
            data=hashtag_df.to_csv(
                index=False
            ).encode("utf-8"),
            file_name="hashtag_report.csv",
            mime="text/csv"
        )

    else:
        st.info("No hashtags available.")

st.divider()

st.caption(
    "AI-generated relevance, quality and engagement "
    "potential scores are qualitative estimates."
)
