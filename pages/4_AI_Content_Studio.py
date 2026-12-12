
import json
import streamlit as st
import pandas as pd

from config import SUPPORTED_PLATFORMS

from modules.brand_voice import get_available_brands

from modules.content_generator import (
    generate_content,
    generate_platform_variations,
    CONTENT_TYPES
)

from modules.similarity import analyze_similarity

from utils.database import (
    fetch_all,
    initialize_database
)


# ==========================================
# PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="AI Content Studio | Spark Digi AI",
    page_icon="✨",
    layout="wide"
)

initialize_database()

st.title("✨ AI Content Studio")

st.caption(
    "Generate original, brand-aligned social media "
    "content powered by Generative AI."
)

brands = get_available_brands()

if not brands:
    st.warning("Please ingest a dataset first.")
    st.stop()


OBJECTIVES = [
    "Increase Engagement",
    "Brand Awareness",
    "Generate Leads",
    "Increase Sales",
    "Educate Audience",
    "Build Community",
    "Product Launch"
]


# ==========================================
# SIMILARITY DISPLAY FUNCTION
# ==========================================

def display_similarity(content, key):

    st.divider()

    st.subheader("🔍 Content Similarity & Originality")

    content_id = content.get("content_id")

    state_key = (
        f"similarity_result_{content_id}_{key}"
    )

    use_semantic = st.checkbox(
        "Enable AI Semantic Similarity",
        value=False,
        key=f"semantic_{key}"
    )

    st.caption(
        "Text similarity checks all available captions. "
        "Semantic similarity uses Gemini embeddings "
        "for the top five textual matches."
    )

    saved_result = content.get(
        "similarity_analysis"
    )

    run_check = st.button(
        "🔍 Run Similarity Check",
        key=f"similarity_button_{key}",
        use_container_width=True
    )

    # Automatic textual similarity check

    if (
        state_key not in st.session_state
        and not saved_result
        and not run_check
    ):

        try:

            result = analyze_similarity(
                caption=content["caption"],
                brand_name=content["brand_name"],
                content_id=content_id,
                use_semantic=False
            )

            st.session_state[state_key] = result

        except Exception as error:

            st.error(
                f"Similarity analysis failed: {error}"
            )

    # Manual textual or semantic similarity check

    if run_check:

        try:

            with st.spinner(
                "Checking content similarity..."
            ):

                result = analyze_similarity(
                    caption=content["caption"],
                    brand_name=content["brand_name"],
                    content_id=content_id,
                    use_semantic=use_semantic,
                    top_k=5
                )

            st.session_state[state_key] = result

        except Exception as error:

            st.error(
                f"Similarity analysis failed: {error}"
            )

    result = st.session_state.get(
        state_key,
        saved_result
    )

    if not result:
        return

    if result.get("references_checked", 0) == 0:

        st.info(
            "No reference content available "
            "for comparison."
        )

        return

    content["similarity_status"] = result["status"]
    content["similarity_analysis"] = result

    c1, c2, c3 = st.columns(3)

    c1.metric(
        "Similarity",
        f"{result['similarity_percentage']}%"
    )

    c2.metric(
        "Estimated Originality",
        f"{result['originality_score']}%"
    )

    c3.metric(
        "References Checked",
        result["references_checked"]
    )

    status = result["status"]

    if (
        status == "Exact Duplicate"
        or result.get("duplicate_detected", False)
    ):

        st.error(
            "Exact duplicate detected. "
            "Regenerate or rewrite the caption."
        )

    elif status == "High Similarity":

        st.error(
            "High similarity detected. "
            "Content revision is recommended."
        )

    elif status == "Moderate Similarity":

        st.warning(
            "Moderate similarity detected. "
            "Review the matching captions."
        )

    else:

        st.success(
            "Low similarity with checked "
            "reference content."
        )

    originality = float(
        result.get("originality_score", 0)
    )

    st.progress(
        min(max(originality / 100, 0.0), 1.0)
    )

    if result.get(
        "semantic_analysis_completed"
    ):

        st.success(
            "Gemini semantic similarity "
            "analysis completed."
        )

        st.caption(
            "Semantic candidates checked: "
            f"{result.get('semantic_candidates_checked', 0)}"
        )

    elif result.get("semantic_error"):

        st.warning(
            "Semantic analysis unavailable. "
            "Showing textual similarity results."
        )

        st.caption(
            result["semantic_error"]
        )

    else:

        st.caption(
            "Analysis mode: TF-IDF textual similarity"
        )

    st.subheader("Top Matching Content")

    matches = result.get("matches", [])

    for match in matches:

        score = (
            match["similarity_score"] * 100
        )

        with st.expander(
            f"{match['reference_id']} | "
            f"{score:.2f}% similarity"
        ):

            st.write(
                "**Source:**",
                match["source"]
            )

            st.write(
                "**Platform:**",
                match["platform"]
            )

            st.write(
                "**Matching Caption:**",
                match["caption"]
            )

            st.write(
                "**Text Similarity:**",
                f"{match['text_similarity'] * 100:.2f}%"
            )

            if "semantic_similarity" in match:

                st.write(
                    "**Semantic Similarity:**",
                    f"{match['semantic_similarity'] * 100:.2f}%"
                )

            st.write(
                "**Classification:**",
                match["classification"]
            )

    st.download_button(
        "⬇ Download Similarity Report",
        data=json.dumps(
            result,
            indent=4,
            ensure_ascii=False
        ),
        file_name=f"similarity_report_{key}.json",
        mime="application/json",
        key=f"similarity_download_{key}"
    )

    st.caption(
        "Originality is a heuristic estimate, "
        "not a guarantee of unique content."
    )


# ==========================================
# CONTENT DISPLAY FUNCTION
# ==========================================

def display_content(content, key):

    if "error" in content:

        st.error(content["error"])
        return

    # Unique widget keys for each generated record

    key = (
        f"{key}_{content.get('content_id', 'new')}"
    )

    st.subheader(content["title"])

    c1, c2, c3 = st.columns(3)

    c1.metric(
        "Platform",
        content["platform"]
    )

    c2.metric(
        "Brand Alignment Estimate",
        f"{content['brand_alignment_score']}%"
    )

    c3.metric(
        "Content Type",
        content["content_type"]
    )

    st.caption(
        "Brand alignment is estimated by the LLM "
        "and is not independently validated."
    )

    # Generated caption

    st.subheader("📝 Generated Caption")

    st.text_area(
        "Caption",
        value=content["caption"],
        height=220,
        key=f"caption_{key}",
        disabled=True
    )

    # Hooks and hashtags

    left, right = st.columns(2)

    with left:

        st.subheader("🎣 Engagement Hooks")

        for index, hook in enumerate(
            content.get("hooks", []),
            start=1
        ):

            st.info(f"{index}. {hook}")

    with right:

        st.subheader("🏷 Hashtags")

        st.code(
            " ".join(
                content.get("hashtags", [])
            ),
            language=None
        )

        st.subheader("Call to Action")

        st.success(
            content.get("call_to_action", "")
        )

    st.divider()

    # Visual concept

    st.subheader("🎨 Visual Concept")

    st.write(
        content.get("visual_concept", "")
    )

    st.subheader("Design Guidelines")

    for guideline in content.get(
        "design_guidelines", []
    ):

        st.write(f"• {guideline}")

    # Video script

    if content.get("video_script"):

        st.divider()

        st.subheader("🎬 Video Script")

        st.write(content["video_script"])

    # Storyboard

    if content.get("storyboard"):

        st.subheader("🎞 Video Storyboard")

        st.caption(
            f"Total scenes: {len(content['storyboard'])}"
        )

        for scene in content["storyboard"]:

            with st.expander(
                f"Scene {scene['scene_number']} "
                f"| {scene['duration']}",
                expanded=True
            ):

                st.write(
                    "**Visual:**",
                    scene["visual"]
                )

                st.write(
                    "**Narration:**",
                    scene["narration"]
                )

                st.write(
                    "**On-screen Text:**",
                    scene["on_screen_text"]
                )

    st.divider()

    # Publishing recommendations

    st.subheader(
        "📅 Publishing Recommendations"
    )

    c1, c2 = st.columns(2)

    with c1:

        st.write("**Recommended Format**")

        st.info(
            content.get(
                "recommended_format",
                "N/A"
            )
        )

    with c2:

        st.write("**Suggested Posting Time**")

        st.info(
            content.get(
                "recommended_posting_time",
                "N/A"
            )
        )

    st.caption(
        "Posting time is an AI suggestion, "
        "not a verified optimal publishing time."
    )

    # Brand alignment

    st.subheader("🎯 Brand Alignment")

    alignment_score = float(
        content.get(
            "brand_alignment_score", 0
        )
    )

    st.progress(
        min(
            max(alignment_score / 100, 0.0),
            1.0
        )
    )

    st.write(
        content.get(
            "brand_alignment_reason", ""
        )
    )

    st.write(
        "**Target Audience:**",
        content.get("target_audience", "")
    )

    # Similarity detection integration

    display_similarity(content, key)

    st.divider()

    # Export content

    st.subheader("⬇ Export Content")

    hashtags = " ".join(
        content.get("hashtags", [])
    )

    hooks = "\n".join(
        content.get("hooks", [])
    )

    guidelines = "\n".join(
        content.get("design_guidelines", [])
    )

    storyboard = json.dumps(
        content.get("storyboard", []),
        indent=2,
        ensure_ascii=False
    )

    similarity = content.get(
        "similarity_analysis", {}
    )

    text_content = (
        f"TITLE: {content['title']}\n\n"
        f"BRAND: {content.get('brand_name', '')}\n"
        f"PLATFORM: {content['platform']}\n"
        f"CONTENT TYPE: {content['content_type']}\n\n"

        f"CAPTION:\n"
        f"{content['caption']}\n\n"

        f"HOOKS:\n"
        f"{hooks}\n\n"

        f"HASHTAGS:\n"
        f"{hashtags}\n\n"

        f"CALL TO ACTION:\n"
        f"{content.get('call_to_action', '')}\n\n"

        f"VISUAL CONCEPT:\n"
        f"{content.get('visual_concept', '')}\n\n"

        f"DESIGN GUIDELINES:\n"
        f"{guidelines}\n\n"

        f"VIDEO SCRIPT:\n"
        f"{content.get('video_script', '')}\n\n"

        f"STORYBOARD:\n"
        f"{storyboard}\n\n"

        f"RECOMMENDED FORMAT:\n"
        f"{content.get('recommended_format', '')}\n\n"

        f"SUGGESTED POSTING TIME:\n"
        f"{content.get('recommended_posting_time', '')}\n\n"

        f"BRAND ALIGNMENT ESTIMATE:\n"
        f"{alignment_score}%\n\n"

        f"SIMILARITY STATUS:\n"
        f"{content.get('similarity_status', 'Not evaluated')}\n\n"

        f"SIMILARITY PERCENTAGE:\n"
        f"{similarity.get('similarity_percentage', 'N/A')}\n\n"

        f"ESTIMATED ORIGINALITY:\n"
        f"{similarity.get('originality_score', 'N/A')}\n\n"

        "NOTE: AI scores are heuristic estimates."
    )

    c1, c2 = st.columns(2)

    with c1:

        st.download_button(
            "⬇ Download Text",
            data=text_content,
            file_name=f"content_{key}.txt",
            mime="text/plain",
            key=f"text_download_{key}"
        )

    with c2:

        st.download_button(
            "⬇ Download JSON",
            data=json.dumps(
                content,
                indent=4,
                ensure_ascii=False
            ),
            file_name=f"content_{key}.json",
            mime="application/json",
            key=f"json_download_{key}"
        )


# ==========================================
# DASHBOARD TABS
# ==========================================

tab1, tab2, tab3 = st.tabs([
    "✨ Generate Content",
    "🌐 Platform Variations",
    "📚 Content History"
])


# ==========================================
# TAB 1 - GENERATE CONTENT
# ==========================================

with tab1:

    st.subheader("Create New Content")

    c1, c2 = st.columns(2)

    with c1:

        brand = st.selectbox(
            "Select Brand",
            brands,
            key="single_brand"
        )

        platform = st.selectbox(
            "Select Platform",
            SUPPORTED_PLATFORMS,
            key="single_platform"
        )

    with c2:

        content_type = st.selectbox(
            "Content Type",
            CONTENT_TYPES,
            key="single_content_type"
        )

        objective = st.selectbox(
            "Content Objective",
            OBJECTIVES,
            key="single_objective"
        )

    topic = st.text_input(
        "Content Topic",
        placeholder=(
            "Example: Sustainable living tips"
        ),
        key="single_topic"
    )

    instructions = st.text_area(
        "Additional Instructions (Optional)",
        placeholder=(
            "Example: Use a friendly tone and "
            "focus on young consumers."
        ),
        key="single_instructions"
    )

    if st.button(
        "✨ Generate AI Content",
        type="primary",
        use_container_width=True,
        key="generate_single"
    ):

        if not topic.strip():

            st.warning("Please enter a topic.")

        else:

            try:

                with st.spinner(
                    "Generating brand-aligned content..."
                ):

                    result = generate_content(
                        brand_name=brand,
                        platform=platform,
                        topic=topic,
                        content_type=content_type,
                        objective=objective,
                        additional_instructions=instructions
                    )

                st.session_state[
                    "generated_result"
                ] = result

                st.success(
                    "Content generated successfully!"
                )

            except Exception as error:

                st.error(
                    f"Content generation failed: {error}"
                )

    if "generated_result" in st.session_state:

        display_content(
            st.session_state["generated_result"],
            "single"
        )


# ==========================================
# TAB 2 - PLATFORM VARIATIONS
# ==========================================

with tab2:

    st.subheader(
        "Multi-Platform Content Generation"
    )

    st.write(
        "Generate platform-specific variations "
        "for Instagram, Facebook and LinkedIn."
    )

    variation_brand = st.selectbox(
        "Brand",
        brands,
        key="variation_brand"
    )

    variation_topic = st.text_input(
        "Topic",
        key="variation_topic"
    )

    c1, c2 = st.columns(2)

    with c1:

        variation_type = st.selectbox(
            "Content Type",
            CONTENT_TYPES,
            key="variation_type"
        )

    with c2:

        variation_objective = st.selectbox(
            "Objective",
            OBJECTIVES,
            key="variation_objective"
        )

    st.caption(
        "Generating all platform variations "
        "may require three Gemini API requests."
    )

    if st.button(
        "Generate Platform Variations",
        type="primary",
        key="generate_variations"
    ):

        if not variation_topic.strip():

            st.warning("Please enter a topic.")

        else:

            try:

                with st.spinner(
                    "Generating platform variations..."
                ):

                    results = (
                        generate_platform_variations(
                            brand_name=variation_brand,
                            topic=variation_topic,
                            content_type=variation_type,
                            objective=variation_objective
                        )
                    )

                st.session_state[
                    "platform_variations"
                ] = results

            except Exception as error:

                st.error(
                    f"Generation failed: {error}"
                )

    if "platform_variations" in st.session_state:

        results = st.session_state[
            "platform_variations"
        ]

        successful = sum(
            "error" not in item
            for item in results
        )

        st.write(
            f"Generated {successful} of "
            f"{len(SUPPORTED_PLATFORMS)} variations."
        )

        if results:

            platform_tabs = st.tabs([
                item["platform"]
                for item in results
            ])

            for index, (tab, item) in enumerate(
                zip(platform_tabs, results)
            ):

                with tab:

                    display_content(
                        item,
                        f"variation_{index}"
                    )


# ==========================================
# TAB 3 - CONTENT HISTORY
# ==========================================

with tab3:

    st.subheader("Generated Content History")

    records = fetch_all(
        """
        SELECT *
        FROM generated_content
        ORDER BY id DESC
        """
    )

    if not records:

        st.info(
            "No generated content available."
        )

    else:

        df = pd.DataFrame(records)

        c1, c2, c3, c4 = st.columns(4)

        c1.metric(
            "Generated Content",
            len(df)
        )

        c2.metric(
            "Platforms",
            df["platform"].nunique()
        )

        c3.metric(
            "Brands",
            df["brand_name"].nunique()
        )

        c4.metric(
            "Similarity Evaluated",
            int(
                df["similarity_score"]
                .notna()
                .sum()
            )
        )

        # History filters

        left, right = st.columns(2)

        with left:

            history_platform = st.selectbox(
                "Filter by Platform",
                ["All"] + SUPPORTED_PLATFORMS,
                key="history_platform"
            )

        with right:

            history_brand = st.selectbox(
                "Filter by Brand",
                ["All"] + brands,
                key="history_brand"
            )

        if history_platform != "All":

            df = df[
                df["platform"] == history_platform
            ]

        if history_brand != "All":

            df = df[
                df["brand_name"] == history_brand
            ]

        display_df = df.copy()

        display_df["similarity_percentage"] = (
            pd.to_numeric(
                display_df["similarity_score"],
                errors="coerce"
            ) * 100
        ).round(2)

        st.dataframe(
            display_df[[
                "id",
                "brand_name",
                "platform",
                "content_type",
                "prompt",
                "similarity_percentage",
                "created_at"
            ]],
            use_container_width=True,
            hide_index=True
        )

        # Inspect saved content

        if not df.empty:

            selected_id = st.selectbox(
                "Select Content ID",
                df["id"].tolist(),
                key="history_content_id"
            )

            selected = df[
                df["id"] == selected_id
            ].iloc[0]

            content = json.loads(
                selected["content_json"]
            )

            content["content_id"] = int(
                selected_id
            )

            content.setdefault(
                "brand_name",
                selected["brand_name"]
            )

            display_content(
                content,
                f"history_{selected_id}"
            )

        else:

            st.info(
                "No content matches the filters."
            )

        st.download_button(
            "⬇ Download Content History",
            data=display_df.to_csv(index=False),
            file_name="content_history.csv",
            mime="text/csv",
            key="history_download"
        )


# ==========================================
# FOOTER
# ==========================================

st.divider()

st.caption(
    "Spark Digi AI | Generative AI Content Studio "
    "& Similarity Intelligence"
)
