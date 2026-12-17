import os
import re
import subprocess
from pathlib import Path

from setuptools import setup
from setuptools_rust import Binding, RustExtension

here = Path(__file__).parent
version = re.search(r'(?m)^version\s*=\s*"([^"]+)"', (here / "Cargo.toml").read_text(encoding="utf-8")).group(1)
host = subprocess.run(["rustc", "-vV"], capture_output=True, text=True).stdout
if "apple" not in (os.environ.get("CARGO_BUILD_TARGET") or re.search(r"host: (\S+)", host).group(1)):
    os.environ.setdefault("CARGO_PROFILE_RELEASE_STRIP", "debuginfo")  # Cargo.toml says why not on macOS

setup(
    name="qlay",
    version=version,
    description="Quantum physics simulator: a simple Python API on a fast core that runs on CPU and GPU.",
    long_description=(here / "readme.md").read_text(encoding="utf-8"),
    long_description_content_type="text/markdown",
    author="plutoniumm",
    license="MIT",
    python_requires=">=3.11",
    packages=["qlay"],
    install_requires=["numpy", "matplotlib"],
    rust_extensions=[RustExtension("qlay._core", path="crates/py/Cargo.toml", binding=Binding.PyO3, py_limited_api=True)],
    options={"bdist_wheel": {"py_limited_api": "cp311"}},
    zip_safe=False,
)
