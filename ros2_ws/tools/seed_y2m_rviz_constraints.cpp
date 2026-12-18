#include <iostream>
#include <stdexcept>
#include <string>

#include <moveit/warehouse/constraints_storage.h>
#include <rclcpp/rclcpp.hpp>
#include <shape_msgs/msg/solid_primitive.hpp>
#include <warehouse_ros/database_loader.h>

int main(int argc, char** argv)
{
  if (argc != 2 && (argc != 3 || std::string(argv[2]) != "--replace"))
    return 2;
  const bool replace = argc == 3;
  constexpr char name[] = "Y2M right wrist - above and inward";
  constexpr char model[] = "y2_m_ds_705vg_description";
  constexpr char group[] = "armright_group";
  constexpr double y_min = -0.585775, z_min = 0.774033;
  rclcpp::init(0, nullptr);
  try
  {
    auto node = std::make_shared<rclcpp::Node>("y2m_seed_constraints");
    node->declare_parameter("warehouse_plugin", "warehouse_ros_sqlite::DatabaseConnection");
    node->declare_parameter("warehouse_host", std::string(argv[1]));
    node->declare_parameter("warehouse_port", 0);
    warehouse_ros::DatabaseLoader loader(node);
    auto db = loader.loadDatabase();
    db->setParams(argv[1], 0, 5.0);
    if (!db->connect())
      throw std::runtime_error("Cannot open local constraint database");

    moveit_msgs::msg::Constraints constraints;
    constraints.name = name;
    auto& rule = constraints.position_constraints.emplace_back();
    rule.header.frame_id = "base_link";
    rule.link_name = "right_tl_robot_link7";
    rule.weight = 1.0;
    auto& box = rule.constraint_region.primitives.emplace_back();
    box.type = shape_msgs::msg::SolidPrimitive::BOX;
    box.dimensions = { 4.0, 4.0, 4.0 };
    auto& pose = rule.constraint_region.primitive_poses.emplace_back();
    pose.orientation.w = 1.0;
    pose.position.y = y_min + 2.0;
    pose.position.z = z_min + 2.0;

    moveit_warehouse::ConstraintsStorage storage(db);
    if (replace || !storage.hasConstraints(name, model, group))
      storage.addConstraints(constraints, model, group);
    moveit_warehouse::ConstraintsWithMetadata stored;
    if (!storage.getConstraints(stored, name, model, group) ||
        stored->position_constraints != constraints.position_constraints)
      throw std::runtime_error("Stored boundary does not match the approved coordinates");
    std::cout << "Verified: " << name << " (" << group << ")" << std::endl;
  }
  catch (const std::exception& e)
  {
    std::cerr << e.what() << '\n';
    rclcpp::shutdown();
    return 1;
  }
  rclcpp::shutdown();
}
