"""Opt-in Linux wheel containing the CMake-built ctypes library."""
import os
from pathlib import Path
import subprocess
import sys

from setuptools import Distribution, setup
from setuptools.command.build_py import build_py


class PlatformDistribution(Distribution):
    def has_ext_modules(self):
        # The wheel must never be tagged as pure Python.
        return True


class NativeBuild(build_py):
    def run(self):
        if not sys.platform.startswith("linux"):
            raise RuntimeError("Bundled native wheels currently require Linux")
        super().run()
        source = Path(__file__).resolve().parent / "native"
        build = Path(self.get_finalized_command("build").build_temp) / "gtc"
        subprocess.run(["cmake", "-S", str(source), "-B", str(build),
                        "-DCMAKE_BUILD_TYPE=Release"], check=True)
        subprocess.run(["cmake", "--build", str(build), "--parallel", "2"], check=True)
        subprocess.run(["ctest", "--test-dir", str(build), "--output-on-failure"], check=True)
        self.copy_file(str(build / "libaxiom_gtc_native.so"),
                       str(Path(self.build_lib) / "axiom_gtc"))


if os.environ.get("GTC_BUILD_NATIVE") == "1":
    setup(distclass=PlatformDistribution, cmdclass={"build_py": NativeBuild})
else:
    setup()
