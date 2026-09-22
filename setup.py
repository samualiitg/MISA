from setuptools import setup, find_packages

setup(
    name="misa",
    version="0.1.0",
    description="Multidataset Independent Subspace Analysis (MISA) and MISA-CT (cross-transformation) in NumPy/SciPy",
    packages=find_packages(exclude=["tests", "examples"]),
    python_requires=">=3.9",
    install_requires=[
        "numpy>=1.23",
        "scipy>=1.9",
    ],
    extras_require={
        "dev": ["pytest>=7.0"],
    },
)
