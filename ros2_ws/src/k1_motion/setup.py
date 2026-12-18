from setuptools import find_packages, setup

data = [
    ("share/ament_index/resource_index/packages", ["resource/k1_motion"]),
    ("share/k1_motion", ["package.xml"]),
]

setup(
    name="k1_motion",
    version="1.0.0",
    packages=find_packages(exclude=["test"]),
    data_files=data,
    install_requires=["setuptools"],
    zip_safe=False,
    maintainer="K1 assembly maintainers",
    maintainer_email="maintainer@example.com",
    description="Profile-driven K1 assembly",
    license="Apache-2.0",
    entry_points={"console_scripts": []},
)
