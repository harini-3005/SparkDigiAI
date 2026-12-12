
import streamlit as st
import plotly.express as px

from utils.database import initialize_database
from modules.ingestion import (
    get_all_posts,
    get_dataset_summary
)

st.set_page_config(
    page_title="Spark Digi AI",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded"
)

initialize_database()

st.markdown("""
<style>
.block-container {
    padding-top: 2rem;
    padding-bottom: 2rem;
}

[data-testid="stMetric"] {
    background-color: #1E293B;
    border: 1px solid #334155;
    padding: 20px;
    border-radius: 12px;
}

[data-testid="stMetricValue"] {
    color: #A78BFA;
}

[data-testid="stSidebar"] {
    background-color: #111827;
}

.hero {
    background: linear-gradient(
        120deg, #312E81, #581C87, #164E63
    );
    padding: 32px;
    border-radius: 16px;
    margin-bottom: 24px;
}

.hero h1 {
    color: white;
    margin: 0;
}

.hero p {
    color: #E2E8F0;
    margin-top: 12px;
}
</style>
""", unsafe_allow_html=True)

with st.sidebar:
    st.title("⚡ Spark Digi AI")
    st.caption("Multimodal Brand Intelligence")

    st.divider()

    st.success("Database Connected")

    st.caption("AI-powered social media analytics")
    st.caption("Version 1.0 | Prototype")

st.markdown("""
<div class="hero">
    <h1>⚡ Spark Digi AI</h1>
    <p>
        Multimodal AI Social Media Content
        & Brand Intelligence Platform
    </p>
    <p>
        Analyze. Understand. Create. Optimize.
    </p>
</div>
""", unsafe_allow_html=True)

df = get_all_posts()
summary = get_dataset_summary()

if df.empty:
    st.warning(
        "No historical posts available. "
        "Visit the Data Ingestion page."
    )
    st.stop()

st.info(
    "Demo dataset: EcoBloom — synthetic historical "
    "social media posts and simulated engagement metrics."
)

st.subheader("📊 Performance Overview")

c1, c2, c3, c4 = st.columns(4)

c1.metric(
    "Total Posts",
    summary["total_posts"]
)

c2.metric(
    "Average Engagement",
    f"{summary['average_engagement_rate']:.2f}%"
)

c3.metric(
    "Total Reach (Summed)",
    f"{summary['total_reach']:,}"
)

c4.metric(
    "Total Impressions",
    f"{summary['total_impressions']:,}"
)

c5, c6, c7, c8 = st.columns(4)

c5.metric("Likes", f"{summary['total_likes']:,}")
c6.metric("Comments", f"{summary['total_comments']:,}")
c7.metric("Shares", f"{summary['total_shares']:,}")
c8.metric("Saves", f"{summary['total_saves']:,}")

st.divider()

left, right = st.columns(2)

with left:
    st.subheader("Platform Distribution")

    platform_data = (
        df["platform"]
        .value_counts()
        .rename_axis("Platform")
        .reset_index(name="Posts")
    )

    fig = px.pie(
        platform_data,
        names="Platform",
        values="Posts",
        hole=0.55,
        color_discrete_sequence=[
            "#8B5CF6",
            "#06B6D4",
            "#34D399"
        ]
    )

    st.plotly_chart(fig, use_container_width=True)

with right:
    st.subheader("Content Format Distribution")

    format_data = (
        df["content_format"]
        .value_counts()
        .rename_axis("Format")
        .reset_index(name="Posts")
    )

    fig = px.bar(
        format_data,
        x="Format",
        y="Posts",
        color="Format",
        color_discrete_sequence=[
            "#8B5CF6",
            "#06B6D4",
            "#34D399"
        ]
    )

    fig.update_layout(showlegend=False)

    st.plotly_chart(fig, use_container_width=True)

st.subheader("📈 Engagement Trend")

trend = df.sort_values("published_at")

fig = px.line(
    trend,
    x="published_at",
    y="engagement_rate",
    markers=True,
    labels={
        "published_at": "Published Date",
        "engagement_rate": "Engagement Rate (%)"
    }
)

fig.update_traces(
    line_color="#A78BFA"
)

st.plotly_chart(fig, use_container_width=True)

st.subheader("🏆 Top Performing Posts")

top_posts = df.nlargest(
    5, "engagement_rate"
)

st.dataframe(
    top_posts[[
        "post_id",
        "platform",
        "content_format",
        "likes",
        "reach",
        "engagement_rate"
    ]],
    use_container_width=True,
    hide_index=True
)

st.divider()

st.caption(
    "Spark Digi AI | Multimodal Brand Intelligence Platform"
)
