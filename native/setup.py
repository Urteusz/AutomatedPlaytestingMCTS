"""Budowa modulu `md2native`.

    pip install pybind11 setuptools
    python native/setup.py build_ext --inplace

Modul laduje obok tego pliku (`native/md2native*.pyd` na Windows,
`.so` na Linuksie), wiec `native/` wystarczy dodac do `sys.path`.
"""

from __future__ import annotations

import os
import sys

from setuptools import Extension, setup

try:
    import pybind11
except ImportError:
    sys.exit("Brak pybind11. Uruchom: pip install pybind11 setuptools")

HERE = os.path.abspath(os.path.dirname(__file__))

if sys.platform == "win32":
    # bez /fp:fast: wynik ma byc co do bitu taki jak w Pythonie
    compile_args = ["/O2", "/Ob3", "/GL", "/arch:AVX2", "/std:c++17", "/EHsc", "/W3"]
    link_args = ["/LTCG"]
else:
    compile_args = ["-O3", "-flto", "-ffp-contract=off", "-std=c++17", "-fno-math-errno", "-Wall"]
    link_args = ["-flto"]

setup(
    name="md2native",
    version="0.1.0",
    description="Natywny silnik MiniDungeons 2 + MCTS dla petli fitnessu GP",
    ext_modules=[
        Extension(
            "md2native",
            sources=[
                os.path.join(HERE, "src", "module.cpp"),
                os.path.join(HERE, "src", "engine.cpp"),
            ],
            include_dirs=[
                pybind11.get_include(),
                os.path.join(HERE, "src"),
            ],
            language="c++",
            extra_compile_args=compile_args,
            extra_link_args=link_args,
        )
    ],
)
