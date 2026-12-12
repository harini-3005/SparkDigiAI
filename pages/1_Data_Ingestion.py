
import streamlit as st

from config import DATA_DIR
from modules.ingestion import (
    load_dataset,
    validate_dataset,
    ingest_dataset,
    get_all_posts,
    get_dataset_summary
)

st.set_page_config(
    page_title="Data Ingestion | Spark Digi AI",
    page_icon="📂",
    layout="wide"
)

st.title("📂 Data Ingestion")

st.caption(
    "Upload, validate and manage historical social media data."
)

st.divider()

st.subheader("Dataset Sources")

col1, col2 = st.columns(2)

with col1:
    st.markdown("### Demo Dataset")

    st.write(
        "Load the EcoBloom synthetic dataset "
        "containing 100 historical posts."
    )

    if st.button(
        "Load EcoBloom Dataset",
        type="primary",
        use_container_width=True
    ):
        with st.spinner("Importing historical posts..."):
            result = ingest_dataset()

        if result["success"]:
            st.success(
                f"{result['inserted']} records saved successfully."
            )
        else:
            for error in result["errors"]:
                st.error(error)

    demo_path = DATA_DIR / "historical_posts.csv"

    if demo_path.exists():
        st.download_button(
            "Download Sample CSV",
            data=demo_path.read_bytes(),
            file_name="historical_posts.csv",
            mime="text/csv",
            use_container_width=True
        )

with col2:
    st.markdown("### Upload Custom Dataset")

    uploaded_file = st.file_uploader(
        "Choose a CSV file",
        type=["csv"]
    )

    if uploaded_file is not None:

        try:
            uploaded_file.seek(0)
            uploaded_df = load_dataset(uploaded_file)

            st.write(
                f"Records detected: {len(uploaded_df)}"
            )

            st.dataframe(
                uploaded_df.head(),
                use_container_width=True,
                hide_index=True
            )

            errors = validate_dataset(uploaded_df)

            if errors:
                for error in errors:
                    st.error(error)

            else:
                st.success("CSV validation passed.")

                if st.button(
                    "Import Uploaded Dataset",
                    type="primary",
                    use_container_width=True
                ):
                    uploaded_file.seek(0)

                    result = ingest_dataset(uploaded_file)

                    if result["success"]:
                        st.success(
                            f"{result['inserted']} records saved."
                        )
                        st.info(
                            f"Duplicates removed: "
                            f"{result['duplicates_removed']}"
                        )
                    else:
                        for error in result["errors"]:
                            st.error(error)

        except Exception as e:
            st.error(f"Unable to process file: {e}")

st.divider()

df = get_all_posts()
summary = get_dataset_summary()

if df.empty:
    st.warning("No records available.")
    st.stop()

st.subheader("Dataset Overview")

c1, c2, c3, c4 = st.columns(4)

c1.metric("Total Posts", summary["total_posts"])
c2.metric("Brands", summary["total_brands"])
c3.metric("Platforms", summary["total_platforms"])

c4.metric(
    "Avg. Engagement",
    f"{summary['average_engagement_rate']:.2f}%"
)

st.subheader("Historical Posts")

f1, f2, f3 = st.columns(3)

with f1:
    platform = st.selectbox(
        "Platform",
        ["All"] + sorted(df["platform"].unique().tolist())
    )

with f2:
    content_format = st.selectbox(
        "Content Format",
        ["All"] + sorted(
            df["content_format"].unique().tolist()
        )
    )

with f3:
    search = st.text_input(
        "Search captions or hashtags"
    )

filtered = df.copy()

if platform != "All":
    filtered = filtered[
        filtered["platform"] == platform
    ]

if content_format != "All":
    filtered = filtered[
        filtered["content_format"] == content_format
    ]

if search:
    filtered = filtered[
        filtered["caption"].str.contains(
            search,
            case=False,
            na=False,
            regex=False
        )
        |
        filtered["hashtags"].str.contains(
            search,
            case=False,
            na=False,
            regex=False
        )
    ]

st.caption(f"Showing {len(filtered)} records")

st.dataframe(
    filtered[[
        "post_id",
        "brand_name",
        "platform",
        "published_at",
        "content_format",
        "caption",
        "hashtags",
        "likes",
        "comments",
        "shares",
        "saves",
        "reach",
        "engagement_rate"
    ]],
    use_container_width=True,
    hide_index=True
)

st.download_button(
    "Export Filtered Dataset",
    data=filtered.to_csv(index=False).encode("utf-8"),
    file_name="sparkdigi_filtered_posts.csv",
    mime="text/csv"
)

st.divider()

st.caption(
    "Custom CSV uploads import metadata only. "
    "Referenced media files must be supplied separately."
)
