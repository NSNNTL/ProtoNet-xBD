from setuptools import setup, find_packages

setup(
    name="protonet-xbd",
    version="1.0.0",
    description="Prototypical Networks for Building Damage Classification on the xBD Dataset",
    author="First Author, Second Author, Third Author",
    author_email="nsnntl@gmail.com",
    url="https://github.com/nsnntl/ProtoNet-xBD",
    license="MIT",
    packages=find_packages(),
    python_requires=">=3.9",
    install_requires=[
        "torch>=2.1.0",
        "torchvision>=0.16.0",
        "timm>=0.9.12",
        "numpy>=1.24.0",
        "pillow>=10.0.0",
        "opencv-python>=4.8.0",
        "matplotlib>=3.7.0",
        "scikit-learn>=1.3.0",
        "shapely>=2.0.0",
        "tqdm>=4.66.0",
        "pyyaml>=6.0",
        "albumentations>=1.3.1",
    ],
    classifiers=[
        "Development Status :: 4 - Beta",
        "Intended Audience :: Science/Research",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
        "License :: OSI Approved :: MIT License",
        "Programming Language :: Python :: 3.9",
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11",
    ],
    keywords="prototypical networks, few-shot learning, satellite imagery, "
             "building damage assessment, disaster response, xBD, xView2",
)
