"""
Teacher RouteScenario with full background traffic support.

This restores the regular leaderboard RouteScenario behavior so the teacher
trainer gets dynamic background vehicles and parked vehicles again.
"""

from leaderboard.scenarios.route_scenario import RouteScenario


class TeacherExperimentRouteScenario(RouteScenario):
    """Teacher trainer RouteScenario that restores full dynamic background traffic."""

    category = "TeacherExperimentRouteScenario"
