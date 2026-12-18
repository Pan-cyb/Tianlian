cmake_minimum_required(VERSION 3.8)
project(k1_assembly_interfaces)
find_package(ament_cmake REQUIRED)
find_package(rosidl_default_generators REQUIRED)
find_package(std_msgs REQUIRED)
find_package(trajectory_msgs REQUIRED)
find_package(moveit_msgs REQUIRED)
rosidl_generate_interfaces(${PROJECT_NAME}
  "msg/Observation.msg" "srv/Observe.srv"
  "srv/ValidateLease.srv" "action/Execute.action"
  "srv/OptimizeTrajectory.srv"
  DEPENDENCIES std_msgs trajectory_msgs moveit_msgs)
ament_export_dependencies(rosidl_default_runtime)
ament_package()
