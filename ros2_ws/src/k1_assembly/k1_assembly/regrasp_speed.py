"""Resolve each relay motion's speed without changing ordinary pick/place speeds."""


# Regrasp stage -> legacy pick/place group (also used for older configurations).
REGRASP_SPEED_STAGES = {
    "regrasp_start_return": "return_home",
    "relay_approach": "approach",
    "relay_grasp": "grasp",
    "relay_lift": "grasp",
    "relay_transfer": "place",
    "relay_release": "place",
    "relay_retreat": "place",
    "regrasp_approach": "approach",
    "regrasp_grasp": "grasp",
    "regrasp_lift": "grasp",
    "regrasp_transfer": "place",
    "regrasp_release": "place",
    "regrasp_retreat": "place",
    "regrasp_final_return": "return_home",
}


def pick_speed_parameters(profile, stage, descent=False):
    pick = profile["pick_place"]
    legacy_stage = REGRASP_SPEED_STAGES.get(stage, stage)
    key = "descent_velocity_scale" if descent else "velocity_scale"
    velocity = pick[key]
    multiplier = pick["speed_multipliers"][legacy_stage]
    if stage in REGRASP_SPEED_STAGES:
        relay = profile.get("regrasp", {})
        multiplier = relay.get("speed_multipliers", {}).get(stage, multiplier)
        velocity = relay.get(key, velocity)
    return {
        "velocity_scale": velocity,
        "trajectory_speed_multiplier": multiplier,
    }
