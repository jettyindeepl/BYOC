from setuptools import setup, find_packages

with open("README.md", "r", encoding="utf-8") as fh:
    long_description = fh.read()

with open("requirements.txt", "r", encoding="utf-8") as fh:
    requirements = [line.strip() for line in fh if line.strip() and not line.startswith("#")]

with open("LICENSE", "r", encoding="utf-8") as fh:
    license_text = fh.read()

setup(
    name="byoc",
    version="2.0.0",
    license="MIT",
    author="Jaganathan Ramkumar",
    author_email="achillesram@gmail.com",
    description="Build Your Own Classifier - An interactive classification system with iterative refinement",
    long_description=long_description,
    long_description_content_type="text/markdown",
    url="https://github.com/jettyindeepl/BYOC",
    packages=find_packages(),
    package_data={
        'src': ['../prompts/*.j2', '../prompts/*.json'],
    },
    include_package_data=True,
    classifiers=[
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.8",
        "Programming Language :: Python :: 3.9",
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11",
        "License :: OSI Approved :: MIT License",
        "Operating System :: OS Independent",
    ],
    python_requires=">=3.8",
    install_requires=requirements,
)
