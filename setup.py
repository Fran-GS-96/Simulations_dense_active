# from setuptools import setup
# from Cython.Build import cythonize
# import numpy as np

# setup(
#     ext_modules=cythonize("abp_engine.pyx"),
#     include_dirs=[np.get_include()],
#     # Add compiler flags for OpenMP (Linux/GCC)
#     extra_compile_args=['-O3', '-fopenmp'],
#     extra_link_args=['-fopenmp'],
# )

from setuptools import setup, Extension
from Cython.Build import cythonize
import numpy as np

# Define the extension module
ext_modules = [
    Extension(
        "abp_engine",
        ["abp_engine.pyx"],
        # /openmp is the flag for Windows MSVC compiler
        # /O2 is for maximum speed optimization
        extra_compile_args=['/openmp', '/O2'],
        extra_link_args=['/openmp'],
    )
]

setup(
    name="ABP Simulation Engine",
    ext_modules=cythonize(
        ext_modules,
        compiler_directives={
            'language_level': "3",
            'boundscheck': False,
            'wraparound': False,
            'cdivision': True
        }
    ),
    include_dirs=[np.get_include()]
)