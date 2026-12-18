from setuptools import find_packages, setup

data = [
    ("share/ament_index/resource_index/packages", ["resource/k1_perception"]),
    ("share/k1_perception", ["package.xml"]),
]

setup(
    name="k1_perception",
    version="1.0.0",
    packages=find_packages(exclude=["test"]),
    data_files=data,
    install_requires=["setuptools"],
    zip_safe=False,
    maintainer="K1 assembly maintainers",
    maintainer_email="maintainer@example.com",
    description="Profile-driven K1 assembly",
    license="Apache-2.0",
    entry_points={"console_scripts": ["main_camera_node=k1_perception.camera_node:main"]},
)
