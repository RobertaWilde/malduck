try:
    from setuptools import find_packages, setup
except ImportError:
    from distutils.core import setup

    def find_packages(where="."):
        import os

        packages = ["malduck"]
        malduck_dir = os.path.join(where, "malduck")
        for root, dirs, _files in os.walk(malduck_dir):
            dirs[:] = [d for d in dirs if not d.startswith("__")]
            for directory in dirs:
                package_dir = os.path.join(root, directory)
                if os.path.exists(os.path.join(package_dir, "__init__.py")):
                    rel = os.path.relpath(package_dir, where)
                    packages.append(rel.replace(os.sep, "."))
        return packages


setup(
    name="malduck",
    version="4.4.1",
    description="Malduck is your ducky companion in malware analysis journeys",
    long_description=open("README.md").read(),
    long_description_content_type="text/markdown",
    author="CERT Polska",
    author_email="info@cert.pl",
    packages=find_packages(exclude=["tests", "tests.*"]),
    package_data={"malduck": ["py.typed"]},
    entry_points={
        "console_scripts": [
            "malduck = malduck.main:main",
        ],
    },
    license="GPLv3",
    include_package_data=True,
    install_requires=open("requirements.txt").read().splitlines(),
    url="https://github.com/CERT-Polska/malduck",
    classifiers=[
        "Programming Language :: Python :: 3",
        "Operating System :: POSIX :: Linux",
    ],
    python_requires=">=3.8",
)
