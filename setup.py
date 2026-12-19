# Copyright (c) 2023, Tri Dao.
# Pure-Python packaging for the flash_attn_3 HPCC (Mars) adaptation layer.
#
# The package is an API adaptation layer on top of FlashAttention-2 (hpcc
# build); it contains no compiled extensions of its own and builds as a
# py3-none-any wheel.
#
# Version line (aligned with the reference wheel naming):
#   3.0.0+mars<HPCC SDK version>torch<torch major.minor>
# Override the whole version string with FA3_WHEEL_VERSION, or the suffix
# components with MARS_HPCC_VERSION / FA3_TORCH_VERSION.

import os

from setuptools import setup

BASE_VERSION = "3.0.0"
HPCC_VERSION = os.environ.get("MARS_HPCC_VERSION", "3.10.2.6")
TORCH_VERSION = os.environ.get("FA3_TORCH_VERSION", "2.13")
VERSION = os.environ.get("FA3_WHEEL_VERSION", f"{BASE_VERSION}+mars{HPCC_VERSION}torch{TORCH_VERSION}")

setup(
    name="flash_attn_3",
    version=VERSION,
    description="FlashAttention-3 API adaptation layer for the Mars HTHPCC stack (FlashAttention-2 backend)",
    long_description=open("README.md").read() if os.path.exists("README.md") else "",
    long_description_content_type="text/markdown",
    author="Mars HTHPCC porting effort",
    license="BSD-3-Clause",
    classifiers=[
        "Programming Language :: Python :: 3",
        "License :: OSI Approved :: BSD License",
        "Operating System :: Unix",
    ],
    python_requires=">=3.8",
    # NOTE: flash_attn (FlashAttention-2, hpcc build) is a runtime requirement
    # but is distributed out-of-band on the target stack; it is intentionally
    # not listed here so the wheel stays installable with --no-index.
    install_requires=[
        "torch",
        "einops",
        "packaging",
        "ninja",
    ],
    packages=["flash_attn_3"],
    py_modules=["flash_attn_interface"],
)