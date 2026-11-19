"""Transparent opportunity suggestions derived from stored achievement labels."""

from collections.abc import Iterable


def recommend_opportunities(
    categories: Iterable[str],
    total_achievements: int,
) -> list[str]:
    """Return simple rule-based suggestions for categories actually on record."""
    if total_achievements <= 0:
        return ["Submit an achievement to receive category-based opportunity suggestions."]

    recorded_categories = set(categories)
    recommendations: list[str] = []
    if recorded_categories.intersection({"Hackathon", "Project"}):
        recommendations.append(
            "Explore national hackathons and innovation grants related to your project work."
        )
    if "Research Publication" in recorded_categories:
        recommendations.append(
            "Look for peer-reviewed student conferences and journals in your research area."
        )
    if recorded_categories.intersection({"Patent", "Project"}):
        recommendations.append(
            "Consider intellectual-property and patent workshops for promising project ideas."
        )
    if "Competition" in recorded_categories:
        recommendations.append(
            "Explore advanced competitions related to your recorded competition experience."
        )
    if "Internship" in recorded_categories:
        recommendations.append(
            "Look for internships that build on the experience recorded in your profile."
        )
    if "Certification" in recorded_categories:
        recommendations.append(
            "Consider advanced certifications that extend your recorded subject knowledge."
        )
    if "Workshop" in recorded_categories:
        recommendations.append(
            "Explore hands-on workshops that deepen skills reflected in your profile."
        )
    if "Sports/Cultural" in recorded_categories:
        recommendations.append(
            "Look for campus or regional programs related to your recorded sports or cultural activities."
        )
    if not recommendations:
        recommendations.append(
            "Explore opportunities aligned with the achievement categories in your profile."
        )
    return recommendations
