
from setuptools import setup, find_packages

setup(
    name="tos-nlp",
    version="0.1.0",
    packages=find_packages(),
    install_requires=[
        "click",
        "flask"
    ],
    entry_points={
        "console_scripts": [
            "nlp=nlp.cli:cli",
        ],
    },
)
