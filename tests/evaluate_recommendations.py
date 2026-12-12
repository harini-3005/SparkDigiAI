
import json

from modules.recommendations import (
    generate_recommendation_report,
    export_strategy_report
)


def main():

    print("=" * 60)
    print("SPARK DIGI AI - INTELLIGENT RECOMMENDATIONS")
    print("=" * 60)

    report = generate_recommendation_report(
        topic="Sustainable living and zero-waste habits",
        brand_name="EcoBloom",
        platform="Instagram"
    )

    print("\nRECOMMENDED HASHTAGS")

    print(
        report["hashtag_recommendations"]
        ["suggested_hashtags"]
    )

    schedule = report["posting_schedule"]

    print("\nBEST POSTING HOURS")

    for item in schedule["best_hours"]:

        print(
            f"{item['formatted_time']} | "
            f"Engagement: {item['average_engagement']}% | "
            f"Posts: {item['post_count']}"
        )

    print("\nBEST POSTING DAYS")

    for item in schedule["best_days"]:

        print(
            f"{item['day']} | "
            f"Engagement: {item['average_engagement']}% | "
            f"Posts: {item['post_count']}"
        )

    print("\nBEST OBSERVED TIME SLOTS")

    for item in schedule["best_time_slots"]:

        print(
            f"{item['time_slot']} | "
            f"Engagement: {item['average_engagement']}% | "
            f"Posts: {item['post_count']}"
        )

    print("\nRECOMMENDED SCHEDULE")

    print(
        json.dumps(
            schedule["recommended_schedule"],
            indent=4
        )
    )

    print("\nCONTENT FORMAT RANKINGS")

    for item in report[
        "content_formats"
    ]["format_rankings"]:

        print(
            f"{item['content_format']} | "
            f"Engagement: {item['average_engagement']}% | "
            f"Posts: {item['post_count']}"
        )

    print("\nPLATFORM RANKINGS")

    for item in report[
        "platform_strategy"
    ]["platform_rankings"]:

        print(
            f"{item['platform']} | "
            f"Engagement: {item['average_engagement']}% | "
            f"Posts: {item['post_count']}"
        )

    output_path = export_strategy_report(
        report
    )

    print(f"\nReport saved: {output_path}")

    print(
        "\nINTELLIGENT RECOMMENDATIONS COMPLETED"
    )


if __name__ == "__main__":

    main()
