
import json

import streamlit as st
import pandas as pd
import plotly.express as px

from config import (
    SUPPORTED_PLATFORMS,
    PROCESSED_DIR
)

from modules.ingestion import get_all_posts

from modules.brand_voice import get_available_brands

from modules.performance import (
    train_performance_model,
    get_model_evaluation,
    predict_engagement,
    compare_content_formats,
    PREDICTIONS_PATH
)

from modules.recommendations import (
    analyze_hashtag_performance,
    recommend_hashtags,
    recommend_posting_schedule,
    recommend_content_formats,
    recommend_platform_strategy,
    generate_recommendation_report
)

from utils.database import (
    initialize_database,
    fetch_all
)


# ==========================================
# PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="Performance Analytics | Spark Digi AI",
    page_icon="📊",
    layout="wide"
)

initialize_database()

st.title("📊 Performance Analytics & Intelligence")

st.caption(
    "Analyze historical engagement, predict content "
    "performance and discover data-driven strategies."
)

posts = get_all_posts()

brands = get_available_brands()

if posts.empty or not brands:

    st.warning(
        "Please ingest historical data first."
    )

    st.stop()


DAYS = [
    "Monday",
    "Tuesday",
    "Wednesday",
    "Thursday",
    "Friday",
    "Saturday",
    "Sunday"
]

FORMATS = [
    "Image",
    "Carousel",
    "Video"
]


# ==========================================
# GLOBAL FILTERS
# ==========================================

left, right = st.columns(2)

with left:

    selected_brand = st.selectbox(
        "Select Brand",
        brands,
        key="analytics_brand"
    )

with right:

    selected_platform = st.selectbox(
        "Select Platform",
        ["All"] + list(SUPPORTED_PLATFORMS),
        key="analytics_platform"
    )

brand_posts = posts[
    posts["brand_name"] == selected_brand
].copy()

filtered_posts = brand_posts.copy()

if selected_platform != "All":

    filtered_posts = filtered_posts[
        filtered_posts["platform"]
        == selected_platform
    ]

filtered_posts["published_at"] = pd.to_datetime(
    filtered_posts["published_at"],
    errors="coerce"
)

filtered_posts["engagement_rate"] = pd.to_numeric(
    filtered_posts["engagement_rate"],
    errors="coerce"
)

filtered_posts = filtered_posts.dropna(
    subset=["engagement_rate"]
)

st.caption(
    "Demo dataset: EcoBloom historical data is synthetic. "
    "Predictions and recommendations are illustrative."
)

st.divider()


# ==========================================
# HELPER FUNCTIONS
# ==========================================

def show_chart(fig, key):

    fig.update_layout(
        template="plotly_dark",
        margin=dict(
            l=15,
            r=15,
            t=50,
            b=15
        ),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)"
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


# ==========================================
# DASHBOARD TABS
# ==========================================

tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs([
    "📈 Overview",
    "🤖 Engagement Prediction",
    "🏷 Hashtag Intelligence",
    "📅 Publishing Strategy",
    "🧪 Model Evaluation",
    "📚 Prediction History"
])


# ==========================================
# TAB 1 - PERFORMANCE OVERVIEW
# ==========================================

with tab1:

    st.subheader("Historical Performance Overview")

    if filtered_posts.empty:

        st.info(
            "No posts available for these filters."
        )

    else:

        total_interactions = (
            filtered_posts["likes"].sum()
            + filtered_posts["comments"].sum()
            + filtered_posts["shares"].sum()
            + filtered_posts["saves"].sum()
        )

        c1, c2, c3, c4 = st.columns(4)

        c1.metric(
            "Total Posts",
            len(filtered_posts)
        )

        c2.metric(
            "Average Engagement",
            f"{filtered_posts['engagement_rate'].mean():.2f}%"
        )

        c3.metric(
            "Total Interactions",
            f"{int(total_interactions):,}"
        )

        c4.metric(
            "Total Reach",
            f"{int(filtered_posts['reach'].sum()):,}"
        )

        c1, c2, c3, c4 = st.columns(4)

        c1.metric(
            "Likes",
            f"{int(filtered_posts['likes'].sum()):,}"
        )

        c2.metric(
            "Comments",
            f"{int(filtered_posts['comments'].sum()):,}"
        )

        c3.metric(
            "Shares",
            f"{int(filtered_posts['shares'].sum()):,}"
        )

        c4.metric(
            "Saves",
            f"{int(filtered_posts['saves'].sum()):,}"
        )

        st.divider()

        # Engagement trend

        trend = filtered_posts.dropna(
            subset=["published_at"]
        ).copy()

        trend["date"] = (
            trend["published_at"].dt.date
        )

        trend = (
            trend.groupby("date", as_index=False)
            ["engagement_rate"].mean()
            .sort_values("date")
        )

        if not trend.empty:

            fig = px.line(
                trend,
                x="date",
                y="engagement_rate",
                markers=True,
                title="Historical Engagement Trend",
                labels={
                    "date": "Publishing Date",
                    "engagement_rate": "Engagement (%)"
                }
            )

            fig.update_traces(
                line_color="#8B5CF6"
            )

            show_chart(
                fig,
                "overview_trend"
            )

        # Platform and format performance

        left, right = st.columns(2)

        with left:

            platform_data = (
                filtered_posts.groupby(
                    "platform",
                    as_index=False
                )["engagement_rate"].mean()
            )

            fig = px.bar(
                platform_data,
                x="platform",
                y="engagement_rate",
                color="platform",
                title="Platform Performance",
                labels={
                    "platform": "Platform",
                    "engagement_rate": "Average Engagement (%)"
                }
            )

            show_chart(
                fig,
                "overview_platform"
            )

        with right:

            format_data = (
                filtered_posts.groupby(
                    "content_format",
                    as_index=False
                )["engagement_rate"].mean()
            )

            fig = px.bar(
                format_data,
                x="content_format",
                y="engagement_rate",
                color="content_format",
                title="Content Format Performance",
                labels={
                    "content_format": "Format",
                    "engagement_rate": "Average Engagement (%)"
                }
            )

            show_chart(
                fig,
                "overview_format"
            )

        # Interaction distribution

        interaction_data = pd.DataFrame({
            "interaction": [
                "Likes",
                "Comments",
                "Shares",
                "Saves"
            ],
            "count": [
                filtered_posts["likes"].sum(),
                filtered_posts["comments"].sum(),
                filtered_posts["shares"].sum(),
                filtered_posts["saves"].sum()
            ]
        })

        left, right = st.columns(2)

        with left:

            fig = px.pie(
                interaction_data,
                names="interaction",
                values="count",
                hole=0.45,
                title="Interaction Distribution"
            )

            show_chart(
                fig,
                "overview_interactions"
            )

        with right:

            fig = px.histogram(
                filtered_posts,
                x="engagement_rate",
                nbins=15,
                title="Engagement Rate Distribution",
                color_discrete_sequence=[
                    "#8B5CF6"
                ]
            )

            show_chart(
                fig,
                "overview_distribution"
            )

        # Top-performing posts

        st.subheader("🏆 Top Performing Posts")

        top_posts = (
            filtered_posts.sort_values(
                "engagement_rate",
                ascending=False
            ).head(10)
        )

        st.dataframe(
            top_posts[[
                "post_id",
                "platform",
                "content_format",
                "caption",
                "likes",
                "comments",
                "shares",
                "saves",
                "engagement_rate"
            ]],
            use_container_width=True,
            hide_index=True
        )

        st.download_button(
            "⬇ Download Performance Data",
            data=filtered_posts.to_csv(
                index=False
            ),
            file_name="historical_performance.csv",
            mime="text/csv",
            key="overview_download"
        )


# ==========================================
# TAB 2 - ENGAGEMENT PREDICTION
# ==========================================

with tab2:

    st.subheader("🤖 AI Engagement Prediction")

    st.write(
        "Estimate the engagement rate of a proposed "
        "social media post using Random Forest regression."
    )

    evaluation = get_model_evaluation()

    if evaluation:

        st.info(
            "Current model: Random Forest Regressor | "
            f"Training brand: {evaluation['brand_name']} | "
            f"Samples: {evaluation['total_samples']}"
        )

    if (
        evaluation
        and evaluation["brand_name"]
        != selected_brand
    ):

        st.warning(
            "The saved model was trained for another "
            "brand or combined data. Train a model "
            "for the selected brand before predicting."
        )

    if st.button(
        "Train / Retrain Performance Model",
        key="train_performance_model"
    ):

        try:

            with st.spinner(
                "Training and evaluating model..."
            ):

                evaluation = train_performance_model(
                    brand_name=selected_brand
                )

            st.success(
                "Model trained successfully."
            )

            st.rerun()

        except Exception as error:

            st.error(str(error))

    # Prediction form

    c1, c2 = st.columns(2)

    with c1:

        prediction_platform = st.selectbox(
            "Publishing Platform",
            SUPPORTED_PLATFORMS,
            index=(
                list(SUPPORTED_PLATFORMS).index(
                    selected_platform
                )
                if selected_platform
                in SUPPORTED_PLATFORMS
                else 0
            ),
            key="prediction_platform"
        )

        prediction_day = st.selectbox(
            "Publishing Day",
            DAYS,
            index=2,
            key="prediction_day"
        )

    with c2:

        prediction_format = st.selectbox(
            "Content Format",
            FORMATS,
            index=2,
            key="prediction_format"
        )

        prediction_hour = st.slider(
            "Publishing Hour (24-hour format)",
            min_value=0,
            max_value=23,
            value=18,
            key="prediction_hour"
        )

    prediction_caption = st.text_area(
        "Proposed Caption",
        value=(
            "Discover five simple ways to live "
            "sustainably and protect our planet every day."
        ),
        height=150,
        key="prediction_caption"
    )

    prediction_hashtags = st.text_input(
        "Hashtags",
        value=(
            "#Sustainability #EcoFriendly "
            "#GreenLiving #EcoBloom"
        ),
        key="prediction_hashtags"
    )

    if st.button(
        "Predict Engagement",
        type="primary",
        use_container_width=True,
        key="predict_engagement_button"
    ):

        if not prediction_caption.strip():

            st.warning(
                "Please enter a caption."
            )

        else:

            try:

                with st.spinner(
                    "Predicting engagement..."
                ):

                    current_evaluation = (
                        get_model_evaluation()
                    )

                    if (
                        not current_evaluation
                        or current_evaluation["brand_name"]
                        != selected_brand
                    ):

                        train_performance_model(
                            brand_name=selected_brand
                        )

                    result = predict_engagement(
                        platform=prediction_platform,
                        content_format=prediction_format,
                        caption=prediction_caption,
                        hashtags=prediction_hashtags,
                        publishing_hour=prediction_hour,
                        day_of_week=DAYS.index(
                            prediction_day
                        )
                    )

                    comparisons = compare_content_formats(
                        platform=prediction_platform,
                        caption=prediction_caption,
                        hashtags=prediction_hashtags,
                        publishing_hour=prediction_hour,
                        day_of_week=DAYS.index(
                            prediction_day
                        )
                    )

                st.session_state[
                    "engagement_prediction_result"
                ] = {
                    "brand": selected_brand,
                    "prediction": result,
                    "comparisons": comparisons
                }

            except Exception as error:

                st.error(
                    f"Prediction failed: {error}"
                )

    saved_prediction = st.session_state.get(
        "engagement_prediction_result"
    )

    if (
        saved_prediction
        and saved_prediction["brand"]
        == selected_brand
    ):

        result = saved_prediction["prediction"]

        comparisons = saved_prediction["comparisons"]

        st.divider()

        st.subheader("Prediction Results")

        st.caption(
            "Results correspond to the last submitted "
            "prediction inputs."
        )

        c1, c2, c3 = st.columns(3)

        c1.metric(
            "Predicted Engagement",
            f"{result['predicted_engagement_rate']}%"
        )

        c2.metric(
            "Platform",
            result["platform"]
        )

        c3.metric(
            "Content Format",
            result["content_format"]
        )

        st.info(
            f"Publishing schedule: "
            f"{result['day_of_week']} at "
            f"{result['publishing_hour']:02d}:00"
        )

        comparison_df = pd.DataFrame(
            comparisons
        )

        fig = px.bar(
            comparison_df,
            x="content_format",
            y="predicted_engagement_rate",
            color="content_format",
            text="predicted_engagement_rate",
            title="Predicted Engagement by Content Format",
            labels={
                "content_format": "Format",
                "predicted_engagement_rate":
                    "Predicted Engagement (%)"
            }
        )

        show_chart(
            fig,
            "prediction_format_comparison"
        )

        if comparisons:

            best = comparisons[0]

            st.success(
                "Highest predicted format: "
                f"{best['content_format']} "
                f"({best['predicted_engagement_rate']}%)"
            )

        with st.expander(
            "Model Input Features"
        ):

            st.json(result["features"])

        download_json(
            "⬇ Download Prediction Report",
            saved_prediction,
            "engagement_prediction.json",
            "prediction_download"
        )

        st.caption(
            "Predictions are estimates based on "
            "historical patterns, not guaranteed outcomes."
        )


# ==========================================
# TAB 3 - HASHTAG INTELLIGENCE
# ==========================================

with tab3:

    st.subheader("🏷 Intelligent Hashtag Recommendations")

    topic = st.text_input(
        "Content Topic",
        value="Sustainable living and zero-waste habits",
        key="hashtag_topic"
    )

    c1, c2 = st.columns(2)

    with c1:

        hashtag_count = st.slider(
            "Number of Hashtags",
            min_value=3,
            max_value=20,
            value=10,
            key="hashtag_count"
        )

    with c2:

        minimum_usage = st.slider(
            "Minimum Historical Usage",
            min_value=1,
            max_value=10,
            value=2,
            key="minimum_hashtag_usage"
        )

    if st.button(
        "Recommend Hashtags",
        type="primary",
        key="recommend_hashtags_button"
    ):

        if not topic.strip():

            st.warning(
                "Please enter a content topic."
            )

        else:

            try:

                result = recommend_hashtags(
                    topic=topic,
                    brand_name=selected_brand,
                    platform=selected_platform,
                    top_n=hashtag_count,
                    minimum_usage=minimum_usage
                )

                st.session_state[
                    "hashtag_result"
                ] = result

            except Exception as error:

                st.error(str(error))

    hashtag_result = st.session_state.get(
        "hashtag_result"
    )

    if (
        hashtag_result
        and hashtag_result["brand_name"]
        == selected_brand
        and hashtag_result["platform"]
        == selected_platform
    ):

        recommendations = hashtag_result[
            "recommendations"
        ]

        if not recommendations:

            st.info(
                "Insufficient historical hashtag data."
            )

        else:

            st.subheader("Recommended Hashtags")

            st.caption(
                f"Topic: {hashtag_result['topic']}"
            )

            st.code(
                hashtag_result["suggested_hashtags"],
                language=None
            )

            recommendation_df = pd.DataFrame(
                recommendations
            )

            fig = px.bar(
                recommendation_df.sort_values(
                    "recommendation_score"
                ),
                x="recommendation_score",
                y="hashtag",
                orientation="h",
                color="average_engagement",
                title="Hashtag Recommendation Ranking",
                labels={
                    "recommendation_score":
                        "Recommendation Score",
                    "hashtag": "Hashtag",
                    "average_engagement":
                        "Average Engagement (%)"
                },
                color_continuous_scale="Viridis"
            )

            show_chart(
                fig,
                "hashtag_recommendation_chart"
            )

            st.dataframe(
                recommendation_df[[
                    "hashtag",
                    "recommendation_score",
                    "topic_relevance",
                    "average_engagement",
                    "usage_count"
                ]],
                use_container_width=True,
                hide_index=True
            )

            download_json(
                "⬇ Download Hashtag Recommendations",
                hashtag_result,
                "hashtag_recommendations.json",
                "hashtag_download"
            )

    st.divider()

    st.subheader("Historical Hashtag Performance")

    historical = analyze_hashtag_performance(
        brand_name=selected_brand,
        platform=selected_platform
    )

    if historical:

        historical_df = pd.DataFrame(
            historical
        )

        c1, c2 = st.columns(2)

        c1.metric(
            "Unique Hashtags",
            len(historical_df)
        )

        most_used = historical_df.sort_values(
            "usage_count",
            ascending=False
        ).iloc[0]

        c2.metric(
            "Most Used Hashtag",
            most_used["hashtag"]
        )

        top_hashtags = historical_df.sort_values(
            "usage_count",
            ascending=False
        ).head(15)

        fig = px.bar(
            top_hashtags,
            x="hashtag",
            y="usage_count",
            color="average_engagement",
            title="Most Frequently Used Hashtags",
            labels={
                "hashtag": "Hashtag",
                "usage_count": "Historical Usage",
                "average_engagement":
                    "Average Engagement (%)"
            }
        )

        show_chart(
            fig,
            "historical_hashtag_chart"
        )

        st.dataframe(
            historical_df[[
                "hashtag",
                "usage_count",
                "average_engagement",
                "maximum_engagement",
                "minimum_engagement"
            ]],
            use_container_width=True,
            hide_index=True
        )

    else:

        st.info(
            "No historical hashtags found."
        )

    st.caption(
        "Hashtag scores use 45% topic relevance, "
        "35% historical engagement and 20% usage frequency. "
        "They do not represent live trending hashtags."
    )


# ==========================================
# TAB 4 - PUBLISHING STRATEGY
# ==========================================

with tab4:

    st.subheader("📅 Intelligent Publishing Strategy")

    minimum_posts = st.slider(
        "Minimum Posts per Recommendation Group",
        min_value=1,
        max_value=10,
        value=2,
        key="strategy_minimum_posts"
    )

    schedule = recommend_posting_schedule(
        brand_name=selected_brand,
        platform=selected_platform,
        minimum_posts=minimum_posts
    )

    formats = recommend_content_formats(
        brand_name=selected_brand,
        platform=selected_platform,
        minimum_posts=minimum_posts
    )

    strategy = recommend_platform_strategy(
        brand_name=selected_brand
    )

    best_slot = schedule.get(
        "recommended_schedule"
    )

    best_hours = schedule.get(
        "best_hours", []
    )

    best_days = schedule.get(
        "best_days", []
    )

    c1, c2, c3 = st.columns(3)

    c1.metric(
        "Best Observed Hour",
        best_hours[0]["formatted_time"]
        if best_hours else "N/A"
    )

    c2.metric(
        "Best Observed Day",
        best_days[0]["day"]
        if best_days else "N/A"
    )

    c3.metric(
        "Best Observed Format",
        formats["recommended_format"]
        or "N/A"
    )

    if best_slot:

        st.success(
            "Highest observed time slot: "
            f"{best_slot['time_slot']} | "
            f"{best_slot['average_engagement']}% "
            "average engagement | "
            f"{best_slot['post_count']} posts"
        )

    else:

        st.info(
            "Insufficient data for a combined "
            "day-and-hour recommendation."
        )

    st.caption(
        "Best individual day and hour are ranked separately. "
        "They should not automatically be combined."
    )

    left, right = st.columns(2)

    with left:

        if best_hours:

            hour_df = pd.DataFrame(
                best_hours
            )

            fig = px.bar(
                hour_df,
                x="formatted_time",
                y="average_engagement",
                color="post_count",
                title="Best Observed Posting Hours",
                labels={
                    "formatted_time": "Hour",
                    "average_engagement":
                        "Average Engagement (%)",
                    "post_count": "Sample Count"
                }
            )

            show_chart(
                fig,
                "strategy_hours"
            )

            st.dataframe(
                hour_df[[
                    "formatted_time",
                    "average_engagement",
                    "post_count"
                ]],
                hide_index=True,
                use_container_width=True
            )

    with right:

        if best_days:

            day_df = pd.DataFrame(
                best_days
            )

            fig = px.bar(
                day_df,
                x="day",
                y="average_engagement",
                color="post_count",
                title="Best Observed Posting Days",
                labels={
                    "day": "Day",
                    "average_engagement":
                        "Average Engagement (%)",
                    "post_count": "Sample Count"
                }
            )

            show_chart(
                fig,
                "strategy_days"
            )

            st.dataframe(
                day_df[[
                    "day",
                    "average_engagement",
                    "post_count"
                ]],
                hide_index=True,
                use_container_width=True
            )

    # Engagement heatmap

    st.subheader("Publishing Time Heatmap")

    heatmap_data = filtered_posts.dropna(
        subset=["published_at"]
    ).copy()

    if not heatmap_data.empty:

        heatmap_data["day"] = (
            heatmap_data["published_at"]
            .dt.day_name()
        )

        heatmap_data["hour"] = (
            heatmap_data["published_at"]
            .dt.hour
        )

        heatmap = heatmap_data.pivot_table(
            index="day",
            columns="hour",
            values="engagement_rate",
            aggfunc="mean"
        )

        counts = heatmap_data.pivot_table(
            index="day",
            columns="hour",
            values="engagement_rate",
            aggfunc="count"
        )

        heatmap = heatmap.reindex(
            index=DAYS,
            columns=range(24)
        )

        counts = counts.reindex(
            index=DAYS,
            columns=range(24)
        )

        heatmap = heatmap.where(
            counts >= minimum_posts
        )

        if heatmap.notna().any().any():

            fig = px.imshow(
                heatmap,
                aspect="auto",
                color_continuous_scale="Viridis",
                labels={
                    "x": "Publishing Hour",
                    "y": "Day",
                    "color": "Engagement (%)"
                },
                title="Historical Engagement by Day and Hour"
            )

            show_chart(
                fig,
                "strategy_heatmap"
            )

        else:

            st.info(
                "Not enough observations for "
                "the selected minimum sample count."
            )

    # Observed time slots

    st.subheader("Top Observed Publishing Slots")

    if schedule.get("best_time_slots"):

        st.dataframe(
            pd.DataFrame(
                schedule["best_time_slots"]
            ),
            use_container_width=True,
            hide_index=True
        )

    else:

        st.info(
            "No time slots meet the sample requirement."
        )

    # Format rankings

    st.subheader("Content Format Rankings")

    if formats["format_rankings"]:

        format_df = pd.DataFrame(
            formats["format_rankings"]
        )

        fig = px.bar(
            format_df,
            x="content_format",
            y="average_engagement",
            color="content_format",
            text="average_engagement",
            title="Historical Content Format Performance",
            labels={
                "content_format": "Format",
                "average_engagement":
                    "Average Engagement (%)"
            }
        )

        show_chart(
            fig,
            "strategy_formats"
        )

        st.dataframe(
            format_df,
            use_container_width=True,
            hide_index=True
        )

    # Platform rankings

    st.subheader("Cross-Platform Strategy")

    st.caption(
        "This comparison includes all platforms "
        "for the selected brand."
    )

    if strategy["platform_rankings"]:

        platform_df = pd.DataFrame(
            strategy["platform_rankings"]
        )

        fig = px.bar(
            platform_df,
            x="platform",
            y="average_engagement",
            color="platform",
            title="Platform Engagement Comparison",
            labels={
                "platform": "Platform",
                "average_engagement":
                    "Average Engagement (%)"
            }
        )

        show_chart(
            fig,
            "strategy_platforms"
        )

        st.dataframe(
            platform_df,
            hide_index=True,
            use_container_width=True
        )

    # Combined strategy report

    strategy_topic = st.text_input(
        "Topic for Combined Strategy Report",
        value="Sustainable living",
        key="strategy_report_topic"
    )

    if st.button(
        "Generate Complete Strategy Report",
        type="primary",
        key="generate_strategy_report"
    ):

        if not strategy_topic.strip():

            st.warning(
                "Please enter a topic."
            )

        else:

            try:

                report = generate_recommendation_report(
                    topic=strategy_topic,
                    brand_name=selected_brand,
                    platform=selected_platform
                )

                # Match the dashboard sample threshold

                report["posting_schedule"] = schedule
                report["content_formats"] = formats

                st.session_state[
                    "complete_strategy_report"
                ] = report

                st.success(
                    "Strategy report generated."
                )

            except Exception as error:

                st.error(str(error))

    report = st.session_state.get(
        "complete_strategy_report"
    )

    if (
        report
        and report["brand_name"] == selected_brand
        and report["platform"] == selected_platform
    ):

        download_json(
            "⬇ Download Complete Strategy Report",
            report,
            "publishing_strategy.json",
            "strategy_report_download"
        )

    st.warning(
        "Publishing recommendations use historical "
        "observations from small samples. Dataset timezone "
        "is not independently verified."
    )


# ==========================================
# TAB 5 - MODEL EVALUATION
# ==========================================

with tab5:

    st.subheader("🧪 Machine Learning Model Evaluation")

    evaluation = get_model_evaluation()

    if not evaluation:

        st.info(
            "Train the performance model first."
        )

    else:

        metrics = evaluation["metrics"]

        baseline = evaluation["baseline"]

        st.write(
            "**Model:**",
            evaluation["model"]
        )

        st.write(
            "**Training Brand:**",
            evaluation["brand_name"]
        )

        st.write(
            "**Evaluation Method:**",
            evaluation["split_method"]
        )

        c1, c2, c3 = st.columns(3)

        c1.metric(
            "Total Samples",
            evaluation["total_samples"]
        )

        c2.metric(
            "Training Samples",
            evaluation["training_samples"]
        )

        c3.metric(
            "Testing Samples",
            evaluation["testing_samples"]
        )

        c1, c2, c3 = st.columns(3)

        c1.metric(
            "MAE",
            f"{metrics['mae']:.4f}"
        )

        c2.metric(
            "RMSE",
            f"{metrics['rmse']:.4f}"
        )

        c3.metric(
            "R² Score",
            f"{metrics['r2']:.4f}"
        )

        st.caption(
            "MAE and RMSE are measured in engagement "
            "percentage points. Lower values are better."
        )

        # Baseline comparison

        st.subheader("Random Forest vs Baseline")

        comparison = pd.DataFrame({
            "Metric": ["MAE", "RMSE"],
            "Random Forest": [
                metrics["mae"],
                metrics["rmse"]
            ],
            "Baseline": [
                baseline["mae"],
                baseline["rmse"]
            ]
        })

        st.dataframe(
            comparison,
            hide_index=True,
            use_container_width=True
        )

        chart_df = comparison.melt(
            id_vars="Metric",
            var_name="Model",
            value_name="Error"
        )

        fig = px.bar(
            chart_df,
            x="Metric",
            y="Error",
            color="Model",
            barmode="group",
            title="Model Error Comparison"
        )

        show_chart(
            fig,
            "evaluation_baseline"
        )

        improvement = baseline.get(
            "mae_improvement_percentage"
        )

        if improvement is not None:

            if improvement >= 0:

                st.success(
                    f"MAE improvement over baseline: "
                    f"{improvement:.2f}%"
                )

            else:

                st.warning(
                    "Random Forest MAE is "
                    f"{abs(improvement):.2f}% "
                    "higher than the baseline."
                )

        # Actual versus predicted engagement

        if PREDICTIONS_PATH.exists():

            prediction_df = pd.read_csv(
                PREDICTIONS_PATH
            )

            if not prediction_df.empty:

                st.subheader(
                    "Actual vs Predicted Engagement"
                )

                fig = px.scatter(
                    prediction_df,
                    x="actual_engagement",
                    y="predicted_engagement",
                    color="platform",
                    hover_data=["post_id"],
                    title="Held-Out Test Predictions",
                    labels={
                        "actual_engagement":
                            "Actual Engagement (%)",
                        "predicted_engagement":
                            "Predicted Engagement (%)"
                    }
                )

                minimum = min(
                    prediction_df[
                        "actual_engagement"
                    ].min(),
                    prediction_df[
                        "predicted_engagement"
                    ].min()
                )

                maximum = max(
                    prediction_df[
                        "actual_engagement"
                    ].max(),
                    prediction_df[
                        "predicted_engagement"
                    ].max()
                )

                fig.add_shape(
                    type="line",
                    x0=minimum,
                    y0=minimum,
                    x1=maximum,
                    y1=maximum,
                    line=dict(
                        color="gray",
                        dash="dash"
                    )
                )

                show_chart(
                    fig,
                    "evaluation_scatter"
                )

                fig = px.line(
                    prediction_df,
                    x="post_id",
                    y=[
                        "actual_engagement",
                        "predicted_engagement"
                    ],
                    markers=True,
                    title="Actual and Predicted Engagement by Post"
                )

                show_chart(
                    fig,
                    "evaluation_prediction_line"
                )

                st.dataframe(
                    prediction_df,
                    hide_index=True,
                    use_container_width=True
                )

        # Feature importance

        st.subheader("Model Feature Importance")

        importance = pd.DataFrame(
            evaluation["feature_importance"]
        )

        if not importance.empty:

            fig = px.bar(
                importance.sort_values(
                    "importance"
                ),
                x="importance",
                y="feature",
                orientation="h",
                color="importance",
                title="Random Forest Feature Importance",
                labels={
                    "importance": "Importance (%)",
                    "feature": "Input Feature"
                },
                color_continuous_scale="Purples"
            )

            show_chart(
                fig,
                "evaluation_importance"
            )

        st.caption(
            "Feature importance indicates model usage, "
            "not causal influence on engagement."
        )

        # Functional testing report

        test_report_path = (
            PROCESSED_DIR
            / "performance_test_report.json"
        )

        if test_report_path.exists():

            test_report = json.loads(
                test_report_path.read_text(
                    encoding="utf-8"
                )
            )

            st.subheader("Functional Testing Results")

            c1, c2, c3, c4 = st.columns(4)

            c1.metric(
                "Total Tests",
                test_report["total_tests"]
            )

            c2.metric(
                "Passed",
                test_report["passed"]
            )

            c3.metric(
                "Failed",
                test_report["failed"]
            )

            c4.metric(
                "Test Pass Rate",
                f"{test_report['test_pass_rate']}%"
            )

            st.dataframe(
                pd.DataFrame(
                    test_report["results"]
                ),
                hide_index=True,
                use_container_width=True
            )

            st.caption(
                "Saved functional test results reflect "
                "the last test execution, not necessarily "
                "the latest retrained model."
            )

            download_json(
                "⬇ Download Functional Test Report",
                test_report,
                "performance_test_report.json",
                "evaluation_test_download"
            )

        # Limitations

        st.subheader("Model Limitations")

        for limitation in evaluation.get(
            "limitations", []
        ):

            st.write(f"• {limitation}")

        download_json(
            "⬇ Download Model Evaluation",
            evaluation,
            "performance_evaluation.json",
            "model_evaluation_download"
        )


# ==========================================
# TAB 6 - PREDICTION HISTORY
# ==========================================

with tab6:

    st.subheader("📚 Saved Engagement Predictions")

    records = fetch_all(
        """
        SELECT *
        FROM performance_predictions
        ORDER BY id DESC
        """
    )

    history = []

    for record in records:

        try:

            details = json.loads(
                record["prediction_json"]
            )

        except (ValueError, TypeError):

            details = {}

        history.append({
            "id": record["id"],
            "platform": record["platform"],
            "content_format": record["content_format"],
            "predicted_engagement":
                record["predicted_engagement"],
            "model_brand": details.get(
                "model_brand",
                "Unknown"
            ),
            "caption": details.get(
                "caption", ""
            ),
            "publishing_day": details.get(
                "day_of_week", ""
            ),
            "publishing_hour": details.get(
                "publishing_hour", ""
            ),
            "created_at": record["created_at"]
        })

    if not history:

        st.info(
            "No saved predictions available."
        )

    else:

        history_df = pd.DataFrame(history)

        history_df = history_df[
            history_df["model_brand"]
            == selected_brand
        ]

        if selected_platform != "All":

            history_df = history_df[
                history_df["platform"]
                == selected_platform
            ]

        if history_df.empty:

            st.info(
                "No saved predictions match "
                "the selected brand and platform."
            )

        else:

            c1, c2, c3 = st.columns(3)

            c1.metric(
                "Saved Predictions",
                len(history_df)
            )

            c2.metric(
                "Average Predicted Engagement",
                f"{history_df['predicted_engagement'].mean():.2f}%"
            )

            c3.metric(
                "Highest Predicted Engagement",
                f"{history_df['predicted_engagement'].max():.2f}%"
            )

            fig = px.bar(
                history_df,
                x=history_df["id"].astype(str),
                y="predicted_engagement",
                color="platform",
                title="Saved Prediction History",
                labels={
                    "x": "Prediction ID",
                    "predicted_engagement":
                        "Predicted Engagement (%)"
                }
            )

            show_chart(
                fig,
                "prediction_history_chart"
            )

            st.dataframe(
                history_df,
                hide_index=True,
                use_container_width=True
            )

            selected_id = st.selectbox(
                "Inspect Prediction ID",
                history_df["id"].tolist(),
                key="inspect_prediction_id"
            )

            selected_record = next(
                (
                    record
                    for record in records
                    if record["id"] == selected_id
                ),
                None
            )

            if selected_record:

                with st.expander(
                    "Complete Prediction Details"
                ):

                    st.json(
                        json.loads(
                            selected_record[
                                "prediction_json"
                            ]
                        )
                    )

            st.download_button(
                "⬇ Download Prediction History",
                data=history_df.to_csv(
                    index=False
                ),
                file_name="prediction_history.csv",
                mime="text/csv",
                key="prediction_history_download"
            )

        st.caption(
            "History may include sample predictions "
            "created during functional testing."
        )


# ==========================================
# FOOTER
# ==========================================

st.divider()

st.caption(
    "Spark Digi AI | Performance Intelligence | "
    "Random Forest + TF-IDF + Historical Analytics"
)
