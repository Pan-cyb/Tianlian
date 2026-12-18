"""Only this gateway may create final trajectories for the new motion policy."""
import copy
import json

from .processing_config import fingerprint,scales


def enabled(motion):
    return bool(motion.cfg['execution'].get('trajectory_processing'))


def motion_scales(motion):
    policy=motion.cfg['execution'].get('trajectory_processing')
    if policy:
        return scales(motion.cfg['execution'].get('motion_limits',policy['default_scales']))
    return {'velocity_scale':.05,'acceleration_scale':.05,'jerk_scale':1.}


def prepare(motion,trajectory):
    from k1_assembly_interfaces.srv import OptimizeTrajectory
    from moveit_msgs.msg import PlanningSceneComponents
    from moveit_msgs.srv import GetPlanningScene
    from rosidl_runtime_py.convert import message_to_ordereddict
    policy=motion.cfg['execution']['trajectory_processing'];limits=motion_scales(motion)
    key=fingerprint({'policy':policy,'scales':limits,'trajectory':message_to_ordereddict(trajectory)})
    records=getattr(motion,'optimization_records',{})
    known=records.get(id(trajectory),{}).get('fingerprint')==key
    query=motion.node.create_client(GetPlanningScene,'/get_planning_scene',callback_group=motion.cb)
    client=motion.node.create_client(OptimizeTrajectory,'/assembly/optimize_trajectory',callback_group=motion.cb)
    timeout=policy['service_timeout_s']
    try:
        if not query.wait_for_service(timeout_sec=timeout) or not client.wait_for_service(timeout_sec=timeout):
            raise ValueError('trajectory processing/planning scene service unavailable; no goal sent')
        request=GetPlanningScene.Request()
        for name in ('SCENE_SETTINGS','ROBOT_STATE','ROBOT_STATE_ATTACHED_OBJECTS','WORLD_OBJECT_NAMES',
                     'WORLD_OBJECT_GEOMETRY','OCTOMAP','TRANSFORMS','ALLOWED_COLLISION_MATRIX','LINK_PADDING_AND_SCALING'):
            request.components.components |= getattr(PlanningSceneComponents,name)
        scene=motion.wait(query.call_async(request),timeout).scene
        req=OptimizeTrajectory.Request(trajectory=copy.deepcopy(trajectory),scene=scene,
            start_state=motion.state(),group_name=motion.group_name,
            velocity_scale=float(limits['velocity_scale']),acceleration_scale=float(limits['acceleration_scale']),
            jerk_scale=float(limits['jerk_scale']),optimize=(policy['mode']=='totg_ruckig' and not known))
        source=records.get(id(trajectory),{}).get('metrics',{})
        req.source_velocity_cap=float(source.get('source_velocity_cap',0.))
        req.source_minimum_duration_s=float(source.get('source_minimum_duration_s',0.))
        result=motion.wait(client.call_async(req),timeout)
        if not result.success:raise ValueError('final trajectory rejected: '+result.message)
    finally:
        motion.node.destroy_client(query);motion.node.destroy_client(client)
    output=result.trajectory
    motion.optimization_records=getattr(motion,'optimization_records',{})
    certificate=dict(fingerprint=fingerprint({'policy':policy,'scales':limits,'trajectory':message_to_ordereddict(output)}),
                     metrics=json.loads(result.metrics_json),version=policy['version'])
    motion.optimization_records[id(output)]=certificate
    print('FINAL_TRAJECTORY',json.dumps(dict(group=motion.group_name,scales=limits,optimized=req.optimize,
        metrics=certificate['metrics'])),flush=True)
    if pose_guard:=getattr(motion,'final_pose_guard',None):motion.audit_pose_path(output,pose_guard)
    return output
