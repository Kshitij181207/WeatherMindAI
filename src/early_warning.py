"""Dynamic, non-official early warning alert generator (pure Python)."""

from typing import Any

_ALERT_ACTIONS: dict[str, tuple[str, list[str]]] = {
    "Low Risk": (
        "Normal monitoring",
        [
            "Continue routine weather monitoring.",
            "No immediate flood-related precaution indicated by available inputs.",
        ],
    ),
    "Moderate Risk": (
        "Monitor weather conditions",
        [
            "Check updated hourly rainfall forecasts over the next 24–72 hours.",
            "Be mindful of localized waterlogging in known low-lying streets or underpasses.",
        ],
    ),
    "High Risk": (
        "Prepare for potential flooding",
        [
            "Monitor official weather bulletins (e.g., IMD / local met agency) frequently.",
            "Avoid parking or storing valuables in basements or low-lying drainage paths.",
            "Review local evacuation routes and emergency contact numbers.",
        ],
    ),
    "Very High Risk": (
        "Increased vigilance and precautionary action",
        [
            "Expect heightened surface runoff or waterlogging in low-lying terrain.",
            "Avoid crossing flooded roads, drains, or swollen waterways.",
            "Closely follow advisories from official disaster-management authorities.",
        ],
    ),
    "Critical Risk": (
        "Urgent warning — follow official emergency guidance",
        [
            "Follow all official emergency, evacuation, and safety instructions immediately.",
            "Move away from flood-prone channels, basements, and unstable slopes.",
            "Do not attempt to travel through moving or standing floodwater.",
        ],
    ),
}


def generate_flood_alert(assessment: dict[str, Any]) -> dict[str, Any]:
    """Build a structured, transparent early warning alert from an assessment.

    Applies a documented hazard-trigger check so static flat/low-lying terrain
    alone does not emit misleading Moderate/High flood alerts during completely
    dry conditions. The raw weighted susceptibility score is always preserved.
    """
    raw_label = assessment["risk_label"]
    score = float(assessment["overall_score"])
    rain = assessment["rainfall_metrics"]
    glofas = assessment.get("glofas_summary") or {}

    accum_24 = rain.get("accum_24h_mm")
    accum_72 = rain.get("accum_72h_mm")
    cur_p = rain.get("current_precip_mm")
    glofas_ratio = glofas.get("relative_discharge_ratio")
    has_surge = bool(glofas_ratio is not None and glofas_ratio >= 1.5)

    # Hazard-trigger gating for operational alert level (never hides raw score).
    is_dry = (
        (cur_p is None or cur_p < 1.0)
        and (accum_24 is None or accum_24 < 3.0)
        and (accum_72 is None or accum_72 < 5.0)
        and not has_surge
    )
    has_heavy_rain_trigger = (
        (accum_24 is not None and accum_24 >= 25.0)
        or (accum_72 is not None and accum_72 >= 50.0)
        or has_surge
    )

    trigger_note: str | None = None
    alert_label = raw_label
    alert_color = assessment["risk_color"]

    if is_dry and raw_label != "Low Risk":
        alert_label = "Low Risk"
        alert_color = "green"
        trigger_note = (
            f"Raw weighted susceptibility is {score:.1f}/100 ({raw_label}), but "
            "alert level is held at Low Risk because current/72 h precipitation is "
            "minimal and no river discharge surge is modeled."
        )
    elif not has_heavy_rain_trigger and raw_label in ("High Risk", "Very High Risk", "Critical Risk"):
        alert_label = "Moderate Risk"
        alert_color = "blue"
        trigger_note = (
            f"Raw weighted susceptibility is {score:.1f}/100 ({raw_label}), but "
            "alert level is capped at Moderate Risk because forecast rainfall does "
            "not yet reach heavy-rain trigger thresholds (25 mm/24 h or 50 mm/72 h)."
        )

    headline, actions = _ALERT_ACTIONS.get(alert_label, _ALERT_ACTIONS["Low Risk"])

    top_drivers = [
        f"{name.title()} ({pts:.1f} pts)"
        for name, pts in assessment["ranked_drivers"][:2]
    ]

    caveats: list[str] = [
        "Preliminary weighted susceptibility index — NOT a validated flood probability.",
        "Unofficial WeatherMind AI assessment — NOT an IMD or government alert.",
    ]
    if trigger_note:
        caveats.insert(0, trigger_note)
    if assessment["redistributed_from"]:
        caveats.append(
            f"Weights redistributed because {', '.join(assessment['redistributed_from'])} "
            "data was unavailable."
        )
    if glofas and not glofas.get("channel_active"):
        caveats.append(
            "GloFAS modeled river discharge snapped to a low/dry grid cell and was excluded from scoring."
        )

    return {
        "location_label": assessment["location_label"],
        "risk_label": alert_label,
        "raw_susceptibility_label": raw_label,
        "risk_color": alert_color,
        "risk_score": score,
        "headline": headline,
        "trigger_note": trigger_note,
        "assessed_at_utc": assessment["assessed_at_utc"],
        "main_contributing_factors": top_drivers,
        "rainfall_forecast_summary": {
            "current_mm": cur_p,
            "accum_24h_mm": accum_24,
            "accum_48h_mm": rain.get("accum_48h_mm"),
            "accum_72h_mm": accum_72,
            "observed_time": rain.get("observed_time"),
        },
        "recommended_actions": actions,
        "caveats": caveats,
        "is_official_warning": False,
    }
