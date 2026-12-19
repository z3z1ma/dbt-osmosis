"""Optional Workbench application."""

import sys

PROFILING_MODULE = "data_profiling" if sys.version_info >= (3, 14) else "ydata_profiling"
