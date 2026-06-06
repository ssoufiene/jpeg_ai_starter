#!/usr/bin/env python3
import shlex
import subprocess
import sys
import sysconfig
from pathlib import Path


def pybind_includes() -> list[str]:
    out = subprocess.check_output(
        [sys.executable, "-m", "pybind11", "--includes"],
        text=True,
    ).strip()
    return shlex.split(out)


def build_one(source_dir: Path, sources: list[str], output_name: str, target_dir: Path) -> None:
    ext_suffix = sysconfig.get_config_var("EXT_SUFFIX")
    if not ext_suffix:
        raise RuntimeError("Could not determine Python extension suffix")

    output_file = source_dir / f"{output_name}{ext_suffix}"
    cmd = [
        "g++",
        "-O3",
        "-Wall",
        "-std=c++14",
        "-fopenmp",
        "-fipa-sra",
        "-shared",
        "-fPIC",
        *pybind_includes(),
        *sources,
        "-o",
        str(output_file.name),
    ]
    subprocess.run(cmd, cwd=source_dir, check=True)
    target_dir.mkdir(parents=True, exist_ok=True)
    target_path = target_dir / output_file.name
    for stale_path in target_dir.glob(f"{output_name}*.so"):
        if stale_path.name != target_path.name:
            stale_path.unlink()
    output_file.replace(target_path)
    print(f"built {target_path}")


def main() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    mans_dir = repo_root / "src/codec/entropy_coding/cpp_exts/mans"
    direct_dir = repo_root / "src/codec/entropy_coding/cpp_exts/direct"

    build_one(
        source_dir=mans_dir,
        sources=["ans.cpp", "compressor.cpp", "decompressor.cpp"],
        output_name="ans",
        target_dir=repo_root / "src/codec/entropy_coding/lib_wrappers/mans",
    )
    build_one(
        source_dir=direct_dir,
        sources=["py_ec_lib_direct.cpp", "ec_lib_direct.cpp"],
        output_name="ec_direct",
        target_dir=repo_root / "src/codec/entropy_coding/lib_wrappers/direct",
    )


if __name__ == "__main__":
    main()
