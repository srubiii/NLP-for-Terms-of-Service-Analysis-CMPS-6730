
from setuptools import setup, find_packages

setup(
    name="tos-nlp",
    version="0.1.0",
    description="NLP for Terms of Service Analysis",
    packages=find_packages(),
    install_requires=[
        "click",
        "flask",
        "datasets", 
        "scikit-learn",
        "pandas",
        "numpy",
        "transformers",
        "accelerate",
        "torch",
        "joblib",
        "matplotlib",
        "tqdm",
        "nbformat",
        "nbclient",
        "pytest",
        "matplotlib",
    ],
    entry_points={
        "console_scripts": [
            "nlp=nlp.cli:cli",
        ],
    },
    python_requires=">=3.10",
)
