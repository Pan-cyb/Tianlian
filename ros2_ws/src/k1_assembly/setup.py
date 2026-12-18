from glob import glob
from setuptools import find_packages, setup
import os

data = [
    ("share/ament_index/resource_index/packages", ["resource/k1_assembly"]),
    ("share/k1_assembly", ["package.xml"]),
]

# Keep the JAKA launch in the source snapshot, not in the Y2-M overlay.
for directory in ["config", "assets"]:
    data.append(("share/k1_assembly/" + directory,
                 [path for path in glob(directory + "/*") if os.path.isfile(path)]))

# Ship station assets, not a machine-specific environment or generated reports.
for directory, subdirectories, filenames in os.walk("data"):
    subdirectories[:] = [
        name
        for name in subdirectories
        if name not in [".venv", "__pycache__", "reports", "ultralytics_config"]
    ]
    included = [
        os.path.join(directory, name)
        for name in filenames
        if not name.endswith((".pyc", ".pyo", ".tmp")) and name != "setup_complete.json"
    ]
    if included:
        data.append(("share/k1_assembly/" + directory.replace(os.sep, "/"), included))

setup(
    name="k1_assembly",
    version="1.0.0",
    packages=find_packages(exclude=["test"]),
    data_files=data,
    install_requires=["setuptools"],
    zip_safe=False,
    maintainer="K1 assembly maintainers",
    maintainer_email="maintainer@example.com",
    description="Profile-driven K1 assembly",
    license="Apache-2.0",
    entry_points={
        "console_scripts": [
            "assembly_client=k1_assembly.client:main",
            "planner_node=k1_assembly.planner_node:main",
            "left_arm_node=k1_assembly.arm_node:left_main",
            "right_arm_node=k1_assembly.arm_node:right_main",
        ]
    },
)
