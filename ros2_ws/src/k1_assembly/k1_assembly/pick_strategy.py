"""Vertical grasp first; relay is considered only when vertical IK is unavailable."""

from .configuration import ConfigurationError


def choose_strategy(runtime, profile, part, fixture, direct_planner, relay_planner):
    try:
        yaws = runtime.vertical_grasp_ik(profile, part, fixture)
    except ValueError as error:
        if getattr(error, "code", None) != "NO_IK":
            raise
        vertical_reason = str(error)
    else:
        failures = []
        for yaw in yaws:
            try:
                plan = direct_planner(runtime, profile, part, fixture, yaw)
                return dict(strategy="direct_vertical", yaw_deg=yaw, plan=plan)
            except ValueError as error:
                failures.append(str(error))
        # Existing IK does not justify changing task semantics after a collision/path failure.
        raise ConfigurationError("DIRECT_PATH_INVALID", "vertical IK exists but direct path failed: "
                                 + "; ".join(failures))
    if not profile.get("regrasp", {}).get("configured"):
        raise ConfigurationError("NO_IK", "vertical grasp has no IK and relay is not configured")
    try:
        selection = relay_planner(runtime, profile, part, fixture, tilted_only=True)
    except ConfigurationError as error:
        if error.code not in ["NO_REGRASP_PATH", "NO_DIRECT_TILTED_PATH"]:
            raise
        failures = runtime.runner.state.get("regrasp_search_errors", [])
        if failures and all(item.get("error_code") == "NO_IK" and
                            item.get("failed_stage") in ["relay_approach", "relay_grasp"]
                            for item in failures):
            raise ConfigurationError("NO_IK", "vertical and tilted grasps have no admissible IK") from error
        raise
    strategy = ("direct_tilted" if profile["regrasp"].get("tilted_transfer_mode") == "direct_to_fixture"
                else "relay")
    return dict(strategy=strategy, vertical_ik_failure=vertical_reason, selection=selection)
