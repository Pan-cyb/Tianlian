"""Pure configuration helpers shared by launch, planning and execution."""
import hashlib
import json
import math
from pathlib import Path


def load_motion_config(directory):
    path=Path(directory)/'motion_limits.json'
    if not path.exists():
        return {'mode':'legacy_safe'}
    data=json.loads(path.read_text(encoding='utf-8'))
    if data['mode'] not in ('totg_ruckig','legacy_safe'):
        raise ValueError('motion processing mode must be totg_ruckig or legacy_safe')
    if data['validation']['sample_period_s']!=.001:
        raise ValueError('this deployment preserves the 1 ms command period')
    scales(data['default_scales'])
    for section,key in [('totg','resample_dt_s'),('validation','slowdown_factor')]:
        x=data[section][key]
        if isinstance(x,bool) or not isinstance(x,(int,float)) or not math.isfinite(x) or x<=0:
            raise ValueError(f'invalid {section}.{key}')
    if data['validation']['slowdown_factor']<=1 or not 0<=data['validation']['slowdown_attempts']<=20:
        raise ValueError('slowdown must increase time with bounded attempts')
    if data['mode']=='totg_ruckig' and (data['controller']['trajectory_interpolation_method']!='spline' or not data['controller']['require_final_validation']):
        raise ValueError('totg_ruckig requires final validation and spline execution')
    for joint,limits in data['joint_limits'].items():
        for field in ('max_velocity','max_acceleration','max_jerk'):
            if not isinstance(limits[field],(float,int)) or not math.isfinite(limits[field]) or limits[field]<=0:
                raise ValueError(f'{joint}: invalid {field}')
    return data


def scales(value):
    if set(value)!={'velocity_scale','acceleration_scale','jerk_scale'}:
        raise ValueError('stage requires velocity_scale, acceleration_scale and jerk_scale')
    for key,number in value.items():
        if isinstance(number,bool) or not isinstance(number,(int,float)) or not math.isfinite(number) or not 0<number<=1:
            raise ValueError(f'{key} must be finite and in (0,1]')
    return dict(value)


def stage_limits(settings,name,defaults):
    return scales(settings.get('motion_limits',{}).get(name,defaults))


def motion_stage_limits(profile,name,command,side,defaults):
    if name.startswith('return_home_'):
        return stage_limits(profile['unload'] if command=='unload' else profile['pick_place'],'return_home',defaults)
    if name.startswith('regrasp_final_return_'):
        return stage_limits(profile.get('regrasp',{}),'regrasp_final_return',defaults)
    if name.startswith('regrasp_start_return_'):
        return stage_limits(profile.get('regrasp',{}),'regrasp_start_return',defaults)
    if name.startswith('unload_'):
        return stage_limits(profile['unload'],'unload_approach' if name=='unload_start_clearance' else name,defaults)
    if name.startswith(('relay_','regrasp_')) or name in ('tilted_transfer','tilted_release','tilted_retreat'):
        return stage_limits(profile.get('regrasp',{}),{'tilted_transfer':'relay_transfer','tilted_release':'relay_release','tilted_retreat':'relay_retreat'}.get(name,name),defaults)
    if command=='fasten_cycle' or side=='right':
        return stage_limits(profile['fastening'],{'after_drive_lift':'lift_raise','drive_lift':'lift_raise'}.get(name,name),defaults)
    return stage_limits(profile['pick_place'],name,defaults)


def fingerprint(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()


def moveit_parameters(data):
    """ROS robot_description_planning limits; all adjustable values live in assembly config."""
    return {'robot_description_planning':{'joint_limits':data['joint_limits'],
        'default_velocity_scaling_factor':data['default_scales']['velocity_scale'],
        'default_acceleration_scaling_factor':data['default_scales']['acceleration_scale']}}


def configure_adapters(moveit_config,data):
    for name in ('ompl','chomp'):
        pipeline=moveit_config.planning_pipelines.get(name)
        if pipeline is not None:
            existing=pipeline.get('request_adapters','').split()
            ordered=data['planning']['request_adapters']
            pipeline['request_adapters']=' '.join(ordered+[x for x in existing if x not in ordered])

