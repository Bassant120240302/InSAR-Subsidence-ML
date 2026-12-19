from setuptools import find_packages, setup

setup(
    name="insar_subsidence_ml",
    version="0.1.0",
    author="Bassant Khedr",
    description="Automated multi-cluster InSAR building subsidence anomaly detection and forecasting pipeline",
    packages=find_packages(),
    python_requires=">=3.10",
)
