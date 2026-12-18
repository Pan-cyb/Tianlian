# Position is deliberately mm; this is NOT geometry_msgs/Pose in SI metres.
# Header stamp is the actual source image exposure timestamp.
std_msgs/Header header
string target
float64[3] position_mm
float64[4] orientation_xyzw
float64 confidence
string confidence_kind
string calibration_id
string quality_json
