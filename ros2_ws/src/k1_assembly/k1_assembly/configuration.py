"""Load one station configuration and one extensible workpiece registry."""

from copy import deepcopy
import hashlib
import json
import math
from pathlib import Path
import re

from .regrasp_speed import REGRASP_SPEED_STAGES
from .workflows import FASTEN_PULSE_ROLES, FASTEN_SPEED_STAGES


class ConfigurationError(ValueError):
    def __init__(self, code, message=None):
        self.code = code if message else "CONFIGURATION"
        super().__init__(message or code)


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def digest(value):
    content = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(content.encode()).hexdigest()


def bundled_data_root(config_dir):
    candidate = Path(config_dir).resolve().parent / "data"
    manifest = candidate / "manifest.json"
    # colcon --symlink-install may link individual data files into package share.
    # Use their common source root so report writes and the local venv stay together.
    return manifest.resolve().parent if manifest.is_symlink() else candidate


def number(value, label, minimum=None, maximum=None):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ConfigurationError(f"{label}: expected a finite number")
    if minimum is not None and value < minimum or maximum is not None and value > maximum:
        raise ConfigurationError(f"{label}: outside [{minimum}, {maximum}]")
    return value


def vector(value, size, label):
    if not isinstance(value, list) or len(value) != size:
        raise ConfigurationError(f"{label}: expected {size} numbers")
    return [number(item, label) for item in value]


class Configuration:
    def __init__(self, config_dir, data_root=None):
        self.directory = Path(config_dir).resolve()
        self.asset_root = (self.directory / "station.json").resolve().parent.parent / "assets"
        self.data_root = Path(data_root or bundled_data_root(self.directory)).expanduser().resolve()
        data_manifest = self.data_root / "manifest.json"
        if data_manifest.is_symlink():
            self.data_root = data_manifest.resolve().parent
        self.station = read_json(self.directory / "station.json")
        self.registry = read_json(self.directory / "workpieces.json")["workpieces"]
        from k1_motion.processing_config import load_motion_config, scales
        motion_file = self.directory / "motion_limits.json"
        if motion_file.exists():
            processing = load_motion_config(self.directory)
            scales(processing["default_scales"])
            self.station["execution"]["trajectory_processing"] = processing
            for profile in self.registry.values():
                for section in ("pick_place", "unload", "fastening", "regrasp"):
                    for limits in profile.get(section, {}).get("motion_limits", {}).values():
                        scales(limits)
        if self.station.get("schema_version") != 1 or not self.registry:
            raise ConfigurationError("unsupported station schema or empty registry")
        number(self.station["table_z_mm"], "station.table_z_mm")
        number(self.station["cycle_timeout_s"], "station.cycle_timeout_s", 10, 7200)
        if set(self.station["arms"]) != {"left", "right"}:
            raise ConfigurationError("station requires left and right arm specifications")
        joint_sets = []
        for side, arm in self.station["arms"].items():
            names = arm["joint_names"]
            if not isinstance(names, list) or len(names) != 7 or len(set(names)) != 7:
                raise ConfigurationError(side + ": expected seven unique joint names")
            joint_sets.append(set(names))
            bounds = arm["workspace_mm"]
            if not isinstance(bounds, list) or len(bounds) != 2:
                raise ConfigurationError(side + ": invalid workspace bounds")
            lower = vector(bounds[0], 3, side + ".workspace.lower")
            upper = vector(bounds[1], 3, side + ".workspace.upper")
            if any(a >= b for a, b in zip(lower, upper)):
                raise ConfigurationError(
                    side + ": workspace lower bounds must be below upper bounds"
                )
            self.data_path(arm["home_file"])
        if joint_sets[0] & joint_sets[1]:
            raise ConfigurationError("left and right joint names overlap")
        self._validate_relay()
        for name, profile in self.registry.items():
            self._validate_profile(name, profile)
        classes = [(p["part"]["class_id"], p["part"]["class_name"]) for p in self.registry.values()]
        if len(set(n for n, _ in classes)) != len(classes) or len(
            set(n for _, n in classes)
        ) != len(classes):
            raise ConfigurationError("workpieces must have distinct model class IDs and names")
        self.fingerprint = digest({"station": self.station, "workpieces": self.registry})

    def _validate_relay(self):
        """Validate the USR-IO808 relay block that replaced the TAS-IO screwdriver.

        The relay node owns pulse timing and publishes per-channel state, so the
        station file only has to describe the module address and the role-to-channel
        map; every channel number must stay within the 8 outputs of the module.
        """
        relay = self.station.get("relay")
        if not isinstance(relay, dict):
            raise ConfigurationError("station requires a relay section")
        for key in ["node_name", "host"]:
            if not isinstance(relay.get(key), str) or not relay[key]:
                raise ConfigurationError(f"relay.{key}: expected a nonempty string")
        number(relay["port"], "relay.port", 1, 65535)
        number(relay["slave_id"], "relay.slave_id", 1, 247)
        number(relay["socket_timeout"], "relay.socket_timeout", 0.05, 10.0)
        number(relay["state_rate_hz"], "relay.state_rate_hz", 1.0, 100.0)
        number(relay["state_timeout_s"], "relay.state_timeout_s", 0.1, 30.0)
        number(relay["tool_hold_s"], "relay.tool_hold_s", 0.5, 600.0)
        channels = relay.get("channels")
        if not isinstance(channels, dict) or "screwdriver" not in channels:
            raise ConfigurationError("relay.channels must include the screwdriver role")
        for role, channel in channels.items():
            if not re.fullmatch(r"[a-z][a-z0-9_]*", role):
                raise ConfigurationError(f"relay channel role must be snake_case: {role}")
            if isinstance(channel, bool) or not isinstance(channel, int) or not 1 <= channel <= 8:
                raise ConfigurationError(f"relay.channels.{role}: expected an integer in 1..8")
        if len(set(channels.values())) != len(channels):
            raise ConfigurationError("relay channels must be distinct")

    def data_path(self, relative):
        if not isinstance(relative, str) or not relative or Path(relative).is_absolute():
            raise ConfigurationError("data paths must be nonempty paths relative to data_root")
        path = (self.data_root / relative).resolve()
        if not path.is_relative_to(self.data_root):
            raise ConfigurationError("data path escapes data_root: " + relative)
        return path

    def workpiece(self, name):
        key = str(name).upper()
        if key not in self.registry:
            raise ConfigurationError("unknown workpiece: " + key)
        return deepcopy(self.registry[key])

    def _validate_profile(self, name, profile):
        if not re.fullmatch(r"[A-Z][A-Z0-9_]*", name) or profile.get("id") != name:
            raise ConfigurationError("invalid workpiece registry ID: " + name)
        dims = vector(profile["part"]["size_mm"], 3, name + ".part.size_mm")
        center_offset = vector(
            profile["part"]["body_center_from_grasp_xy_mm"],
            2,
            name + ".part.body_center_from_grasp_xy_mm",
        )
        if any(abs(offset) >= size / 2 for offset, size in zip(center_offset, dims[:2])):
            raise ConfigurationError(
                name + ": grasp reference lies outside the configured body box"
            )
        if min(dims) <= 0:
            raise ConfigurationError(name + ": dimensions must be positive")
        number(profile["part"]["observation_height_mm"], name + ".observation_height", 0)
        if type(profile["part"]["class_id"]) is not int or profile["part"]["class_id"] < 0:
            raise ConfigurationError(name + ": invalid class_id")
        if type(profile["part"]["physical_wide_axis_sign"]) is not int or profile["part"][
            "physical_wide_axis_sign"
        ] not in [-1, 1]:
            raise ConfigurationError(name + ": invalid physical_wide_axis_sign")
        pick = profile["pick_place"]
        number(
            pick.get("placement_tilt_angle_deg", 10.0),
            name + ".pick_place.placement_tilt_angle_deg", 0, 30,
        )
        for key in ["grasp_height_mm", "release_height_mm", "hover_tip_z_mm"]:
            number(pick[key], name + "." + key)
        if not 0 < pick["grasp_height_mm"] < dims[2]:
            raise ConfigurationError(name + ": grasp must be inside the part height")
        table = self.station["table_z_mm"]
        if pick["hover_tip_z_mm"] <= table + max(
            pick["grasp_height_mm"], pick["release_height_mm"]
        ):
            raise ConfigurationError(name + ": hover must be above grasp/release")
        number(pick.get("grasp_offset_toward_wide_mm", 0.0),
               name + ".pick_place.grasp_offset_toward_wide_mm", 0)
        vector(pick["placement_offset_world_xy_mm"], 2, name + ".placement_offset")
        number(pick["wide_end_world_yaw_deg"], name + ".wide_end_yaw")
        speeds = pick["speed_multipliers"]
        if set(speeds) != {"approach", "grasp", "place", "return_home"}:
            raise ConfigurationError(name + ": invalid speed stage names")
        for stage, value in speeds.items():
            number(value, name + ".speed." + stage, 0.1, 3.0)
        for key in ["velocity_scale", "descent_velocity_scale"]:
            number(pick[key], name + "." + key, 0.01, 1.0)
        relay = profile.get("regrasp")
        if relay is not None and type(relay.get("configured")) is not bool:
            raise ConfigurationError(name + ": regrasp.configured must be boolean")
        if relay is not None and relay.get("tilted_transfer_mode", "staging_regrasp") not in (
            "staging_regrasp", "direct_to_fixture",
        ):
            raise ConfigurationError(name + ": invalid regrasp.tilted_transfer_mode")
        if relay is not None:
            for key in ["velocity_scale", "descent_velocity_scale"]:
                if key in relay:
                    number(relay[key], name + ".regrasp." + key, 0.1, 10.0)
        if relay is not None and "speed_multipliers" in relay:
            multipliers = relay["speed_multipliers"]
            if not isinstance(multipliers, dict) or set(multipliers) != set(REGRASP_SPEED_STAGES):
                raise ConfigurationError(name + ": invalid regrasp speed stage names")
            for stage, value in multipliers.items():
                number(value, name + ".regrasp.speed." + stage, 0.1, 3.0)
        if relay and relay["configured"]:
            number(relay.get("approach_distance_limit_mm", 150.0),
                   name + ".regrasp.approach_distance_limit_mm", 1, 500)
            vector(relay["staging_offset_world_xy_mm"], 2, name + ".regrasp.offset")
            number(relay["staging_yaw_world_deg"], name + ".regrasp.yaw")
            number(relay["release_clearance_mm"], name + ".regrasp.release_clearance", 0.5, 3)
            number(relay["retreat_mm"], name + ".regrasp.retreat", 30, 150)
            if (not relay["keypoints"] or len(set(relay["keypoints"])) != len(relay["keypoints"])
                or set(relay["keypoints"]) - {"grasp", "wide", "narrow"}):
                raise ConfigurationError(name + ": invalid regrasp keypoints")
            if (not isinstance(relay["tilt_axes"], list) or not relay["tilt_axes"]
                or len(relay["tilt_axes"]) > 2 or set(relay["tilt_axes"]) - {"x", "y"}):
                raise ConfigurationError(name + ": invalid tilt axes")
            angles = relay["tilt_angles_deg"]
            if not isinstance(angles, list) or not angles or len(angles) > 13:
                raise ConfigurationError(name + ": expected 1..13 tilt angles")
            for angle in angles:
                number(angle, name + ".regrasp.tilt", -90, 90)
            by_point = relay.get("grasp_heights_by_keypoint_mm")
            if by_point is not None:
                if not isinstance(by_point, dict) or set(by_point) != set(relay["keypoints"]):
                    raise ConfigurationError(name + ": regrasp heights must match keypoints")
                height_lists = by_point.values()
            else:
                height_lists = [relay.get("grasp_heights_mm")]
            for heights in height_lists:
                if not isinstance(heights, list) or not 1 <= len(heights) <= 4:
                    raise ConfigurationError(name + ": expected 1..4 grasp heights per keypoint")
                for height in heights:
                    number(height, name + ".regrasp.grasp_height", 1, dims[2] - 1)
            second_height = number(
                relay.get("second_grasp_height_mm", pick["grasp_height_mm"]),
                name + ".regrasp.second_grasp_height_mm", 1, dims[2] - 1,
            )
            second_release = pick["release_height_mm"] + second_height - pick["grasp_height_mm"]
            if pick["hover_tip_z_mm"] <= table + max(second_height, second_release):
                raise ConfigurationError(name + ": regrasp hover must be above second grasp/release")
        fixture = profile["fixture"]
        tag = fixture["tag"]
        if tag.get("dictionary") != "DICT_4X4_50" or tag.get("axes") not in [
            "printed_x_right_y_down",
            "printed_x_down_y_right",
            "printed_x_right_y_up",
        ]:
            raise ConfigurationError(name + ": unsupported Tag dictionary or axis convention")
        if type(tag["marker_id"]) is not int or not 0 <= tag["marker_id"] < 50:
            raise ConfigurationError(name + ": invalid Tag ID")
        number(tag["marker_size_mm"], name + ".marker_size", 1)
        number(tag["height_above_table_mm"], name + ".tag_height", 0)
        vector(tag["fixture_center_in_tag_mm"], 3, name + ".fixture_center")
        shape = fixture["collision"]
        if shape["kind"] not in ["box", "mesh"]:
            raise ConfigurationError(name + ": fixture kind must be box or mesh")
        vector(shape["size_mm"], 3, name + ".fixture.size")
        if profile["startup"]["open_gripper"] is not True:
            raise ConfigurationError(name + ": startup must explicitly open the gripper")
        if not profile["workflow"] or len(set(profile["workflow"])) != len(profile["workflow"]):
            raise ConfigurationError(name + ": empty or duplicate workflow phases")
        if set(profile["workflow"]) - {"pick_place", "fasten_cycle", "unload"}:
            raise ConfigurationError(name + ": unknown workflow phase")
        fastening = profile.get("fastening")
        if fastening:
            for key in ["align_descent_mm", "drive_descent_mm"]:
                number(fastening[key], name + ".fastening." + key, 0.1, 100)
            if "after_drive_lift_mm" in fastening:
                number(
                    fastening["after_drive_lift_mm"],
                    name + ".fastening.after_drive_lift_mm",
                    0.1,
                    100,
                )
            pulses = fastening.get("pulse_s")
            if not isinstance(pulses, dict) or set(pulses) != set(FASTEN_PULSE_ROLES):
                raise ConfigurationError(
                    name + ".fastening.pulse_s must define exactly " + "/".join(FASTEN_PULSE_ROLES)
                )
            for role, value in pulses.items():
                number(value, name + ".fastening.pulse_s." + role, 0.05, 30)
            number(fastening.get("settle_s", 0.0), name + ".fastening.settle_s", 0, 5)
            for key in ["velocity_scale", "descent_velocity_scale"]:
                number(fastening[key], name + ".fastening." + key, 0.01, 1.0)
            number(fastening["speed_multiplier"], name + ".fastening.speed_multiplier", 0.1, 3.0)
            # 可选：只给个别阶段提速，未写的阶段沿用上面的整体倍率。
            overrides = fastening.get("speed_multipliers")
            if overrides is not None:
                if not isinstance(overrides, dict) or set(overrides) - set(FASTEN_SPEED_STAGES):
                    raise ConfigurationError(name + ": invalid fastening speed stage names")
                for stage, value in overrides.items():
                    number(value, name + ".fastening.speed." + stage, 0.1, 3.0)
            # 可选：单独改某个阶段的速度缩放。倍率 3.0 是共享运动库的硬上限，
            # 想更快只能抬速度缩放（上限 1.0，远未用满）。
            scales = fastening.get("speed_scales")
            if scales is not None:
                if not isinstance(scales, dict) or set(scales) - set(FASTEN_SPEED_STAGES):
                    raise ConfigurationError(
                        name + ": invalid fastening speed scale stage names"
                    )
                for stage, value in scales.items():
                    number(value, name + ".fastening.speed_scale." + stage, 0.01, 1.0)
            # 可选：拧紧时与电批同进同出的脉冲通道（B 工件的退杆）；电批本身由
            # tool_set 管，不允许写进来。
            companions = fastening.get("drive_hold_roles")
            if companions is not None:
                if (
                    not isinstance(companions, list)
                    or len(set(companions)) != len(companions)
                    or set(companions) - set(FASTEN_PULSE_ROLES)
                ):
                    raise ConfigurationError(
                        name
                        + ".fastening.drive_hold_roles must list distinct pulse roles: "
                        + "/".join(FASTEN_PULSE_ROLES)
                    )
            if fastening.get("configured"):
                # 电批必须至少通电这么久才算拧紧；上限不能超过继电器的 tool_hold_s。
                number(
                    fastening.get("screwdriver_on_min_s"),
                    name + ".fastening.screwdriver_on_min_s",
                    0.1,
                    min(30.0, float(self.station["relay"]["tool_hold_s"])),
                )
                path = self.data_path(fastening["standby_file"])
                # 离线校验可能拿不到 data_root；缺文件由 preflight 报 MISSING_RESOURCE。
                teaching = read_json(path) if path.is_file() else {}
                tip_z = (teaching.get("tcp_mm") or [None, None, None])[2]
                if tip_z is not None:
                    lowest = tip_z - fastening["align_descent_mm"] - fastening["drive_descent_mm"]
                    if lowest <= self.station["table_z_mm"] + 1.0:
                        raise ConfigurationError(
                            f"{name}: fastening standby tip {tip_z:.1f}mm minus d1+d2 "
                            f"reaches {lowest:.1f}mm, at or below the table "
                            f"{self.station['table_z_mm']:.1f}mm; re-teach or reduce the descents"
                        )
        unload = profile.get("unload")
        if unload and unload.get("configured"):
            vector(unload["pickup_offset_world_xy_mm"], 2, name + ".unload.pickup_offset")
            if "output_offset_world_xy_mm" in unload:
                vector(unload["output_offset_world_xy_mm"], 2, name + ".unload.output_offset")
            else:
                vector(unload["translate_world_xy_mm"], 2, name + ".unload.translate")
            for key in ["pickup_height_mm", "release_height_mm"]:
                number(unload[key], name + ".unload." + key, 1)
            if "hover_tip_z_mm" in unload:
                hover = number(unload["hover_tip_z_mm"], name + ".unload.hover_tip_z_mm")
                if hover <= table + max(unload["pickup_height_mm"], unload["release_height_mm"]):
                    raise ConfigurationError(name + ": unload hover must be above grasp/release")
            else:
                for key in ["approach_clearance_mm", "lift_mm", "retreat_mm"]:
                    number(unload[key], name + ".unload." + key, 1)
            for key in ["velocity_scale", "descent_velocity_scale"]:
                number(unload[key], name + ".unload." + key, 0.01, 1.0)
            # Unload TCP heights are independently calibrated against the table.
            # Do not derive their allowed values from pick_place calibration.
            # Actual payload penetration is checked using the scene body at runtime.
            number(
                unload.get("max_output_bottom_clearance_mm", 5.0),
                name + ".unload.max_output_bottom_clearance_mm", 0, dims[2],
            )
            expected_stages = {
                "unload_approach", "unload_grasp", "unload_lift", "unload_transfer",
                "unload_release", "unload_retreat",
            }
            if set(unload["speed_multipliers"]) != expected_stages:
                raise ConfigurationError(name + ": invalid unload speed stage names")
            for value in unload["speed_multipliers"].values():
                number(value, name + ".unload.speed_multiplier", 0.1, 3.0)

    def preflight(self, name, phases, execute, arguments):
        """Validate every requested phase before allowing the first phase to move."""
        profile = self.workpiece(name)
        automatic = "pick_place" in phases and profile.get("regrasp", {}).get("configured")
        if "regrasp" in phases or automatic:
            if not profile.get("regrasp", {}).get("configured"):
                raise ConfigurationError("NOT_CONFIGURED", name + ".regrasp is not configured")
            if arguments.get("resume_report"):
                raise ConfigurationError("RECOVERY_REQUIRED", "start a new regrasp trial; checkpoint resume is disabled")
        loaded = arguments.get("fixture_loaded_confirmed", False)
        if type(loaded) is not bool:
            raise ConfigurationError("fixture_loaded_confirmed must be a boolean")
        if loaded and (phases != ["unload"] or arguments.get("fixture_empty_confirmed")):
            raise ConfigurationError(
                "fixture_loaded_confirmed requires standalone unload and a nonempty fixture"
            )
        if execute and any(phase in phases for phase in ["pick_place", "regrasp", "unload"]):
            key = "fixture_empty_confirmed" if any(p in phases for p in ["pick_place", "regrasp"]) else "output_clear_confirmed"
            if arguments.get(key) is not True:
                raise ConfigurationError(
                    "CONFIRMATION_REQUIRED", key + " must be true for this request"
                )
            if "unload" in phases and arguments.get("output_clear_confirmed") is not True:
                raise ConfigurationError(
                    "CONFIRMATION_REQUIRED", "output_clear_confirmed must be true"
                )
        needed = []
        for phase in phases:
            if phase in ["pick_place", "regrasp", "unload"]:
                needed.append(self.station["arms"]["left"]["home_file"])
            if phase == "fasten_cycle":
                fasten = profile.get("fastening")
                if not fasten or not fasten.get("configured"):
                    raise ConfigurationError(
                        "NOT_CONFIGURED", name + ".fastening has not been calibrated"
                    )
                needed += [
                    self.station["arms"]["right"]["home_file"],
                    fasten["standby_file"],
                ]
            if phase == "unload" and (
                not profile.get("unload") or not profile["unload"].get("configured")
            ):
                raise ConfigurationError("NOT_CONFIGURED", name + ".unload has not been calibrated")
        if execute:
            for relative in needed:
                if not self.data_path(relative).is_file():
                    raise ConfigurationError("MISSING_RESOURCE", str(self.data_path(relative)))
                read_json(self.data_path(relative))
        return profile

    def phases(self, name, command):
        if command == "full_cycle":
            return self.workpiece(name)["workflow"]
        if command in ["pick_place", "regrasp", "unload", "fasten_cycle", "prepare_scene", "move_pose"]:
            return [command]
        raise ConfigurationError("unknown command: " + command)

