"""
Setup script for Velmora MVP
"""

from setuptools import setup, find_packages
from pathlib import Path

# Read README
readme_path = Path(__file__).parent / "README.md"
if readme_path.exists():
    with open(readme_path, "r", encoding="utf-8") as f:
        long_description = f.read()
else:
    long_description = "Velmora MVP - Bond Demand Absorption Prediction System"

# Read requirements
requirements_path = Path(__file__).parent / "requirements.txt"
if requirements_path.exists():
    with open(requirements_path, "r") as f:
        requirements = [line.strip() for line in f if line.strip() and not line.startswith("#")]
else:
    requirements = []

setup(
    name="velmora-mvp",
    version="1.0.0",
    author="Velmora Team",
    author_email="velmora@example.com",
    description="Kazakhstan Bond Market Demand Absorption Prediction System",
    long_description=long_description,
    long_description_content_type="text/markdown",
    url="https://github.com/your-org/velmora-mvp",
    packages=find_packages(),
    classifiers=[
        "Development Status :: 4 - Beta",
        "Intended Audience :: Financial and Insurance Industry",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
        "License :: OSI Approved :: MIT License",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.11",
    ],
    python_requires=">=3.11",
    install_requires=requirements,
    entry_points={
        "console_scripts": [
            "velmora=run:main",
        ],
    },
    include_package_data=True,
    package_data={
        "velmora_mvp": ["config.yaml"],
    },
)
