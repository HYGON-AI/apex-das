# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: BSD-3-Clause

"""Exercise JIT tooling without installing Apex or compiling GPU code."""

import importlib.util
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


def load_builder_module(path):
    spec = importlib.util.spec_from_file_location(f"ops.{path.stem}", path)
    module = importlib.util.module_from_spec(spec)
    with patch.dict(sys.modules, {"ops.builder": Mock(CUDAOpBuilder=object, CPUOpBuilder=object)}):
        spec.loader.exec_module(module)
    return module


class TestJitScripts(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.work = Path(temp.name)

    def test_nvcc_flags(self):
        path = ROOT / "op_builder/fused_weight_gradient_mlp.py"
        module = load_builder_module(path)
        builder = Mock()
        builder.version_dependent_macros.return_value = ["-DTEST"]
        builder.compute_capability_args.return_value = ["-gencode=test"]
        for rocm in (True, False):
            builder.is_rocm_pytorch.return_value = rocm
            flags = module.FusedWeightGradientMlpCudaBuilder.nvcc_args(builder)
            self.assertIn("-DTEST", flags)
            self.assertEqual(flags.count("-gencode=test"), int(not rocm))
        builder.compute_capability_args.assert_called_once_with()

    def test_generator(self):
        (self.work / "op_builder").mkdir()
        (self.work / "compatibility").mkdir()
        cases = [
            ("Y", "contrib/csrc/a.cpp", "CUDA", ["contrib/csrc"]),
            ("", "contrib/csrc/a.cpp, csrc/b.cu", "CUDA", ["contrib/csrc", "csrc"]),
            ("y", "csrc/a.cpp, ./contrib/csrc/b.cpp, csrc/c.cpp", "CUDA", ["csrc", "contrib/csrc"]),
            ("N", "csrc/a.cpp", "CPU", ["csrc"]),
        ]
        for i, (answer, sources, kind, paths) in enumerate(cases):
            name = f"op{i}"
            result = subprocess.run(
                [sys.executable, str(ROOT / "scripts/jit_module.py"), name],
                cwd=self.work, input=f"{answer}\n{sources}\n", text=True, capture_output=True, check=True,
            )
            module = load_builder_module(self.work / "op_builder" / f"{name}.py")
            builder = getattr(module, f"Op{i}Builder")
            self.assertEqual(builder.INCLUDE_FLAG, f"APEX_BUILD_{kind}_OPS")
            self.assertEqual(builder.include_paths(None), paths)
            self.assertTrue((self.work / "compatibility" / f"{name}.py").is_file())
            self.assertIn("JIT module added", result.stdout)

    def test_missing_module_name(self):
        (self.work / "op_builder").mkdir()
        (self.work / "op_builder/bad.py").touch()
        result = subprocess.run(
            [sys.executable, str(ROOT / "scripts/jit_module.py"), "bad"],
            cwd=self.work, text=True, capture_output=True,
        )
        self.assertEqual(result.returncode, 1)
        self.assertIn("Module name for builder bad not found", result.stdout)
        self.assertNotIn("JIT module added", result.stdout)

    def run_build(self, *args):
        # No external commands are available, even if a new branch is added.
        mocks = """
git() { echo git "$@"; }
make() { echo make "$@"; }
pip() { echo pip "$@"; }
python() { echo python "$@"; }
"""
        return subprocess.run(
            ["/bin/sh", "-c", mocks + (HERE / "build.sh").read_text(), "build.sh", "condition", *args],
            cwd=self.work, env={"PATH": str(self.work)}, text=True, capture_output=True,
        )

    def test_invalid_condition_has_no_side_effects(self):
        for args in ((), ("",), ("0",), ("14",), ("abc",)):
            result = self.run_build(*args)
            self.assertEqual(result.returncode, 2)
            self.assertEqual(result.stdout, "")

    def test_wheel_installation(self):
        for condition in range(8, 14):
            result = self.run_build(str(condition))
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn("python -m build", result.stdout)
            self.assertEqual(result.stdout.splitlines()[-1], "pip install dist/apex-*.whl")

    def test_l0_log_is_separate(self):
        for directory in ("tests/L0", "apex/contrib/test", "tests/distributed/synced_batchnorm"):
            (self.work / directory).mkdir(parents=True)
        mocks = """
sh() { if [ "$1" = run_rocm.sh ]; then echo 'sample FAILED'; fi; }
torchrun() { :; }
python() {
    case "$1" in
        *load_extra_extensions.py) echo 'ERROR: unrelated extension' ;;
        *count_failed_unit_tests.py) "$PYTHON" "$COUNTER" "$2" ;;
        *) echo 0 ;;
    esac
}
"""
        output = subprocess.check_output(
            ["/bin/sh", "-c", mocks + (HERE / "run_tests.sh").read_text(), "run_tests.sh", "condition", "1"],
            cwd=self.work, text=True,
            env={"PYTHON": sys.executable, "COUNTER": str(HERE / "count_failed_unit_tests.py")},
        )
        self.assertEqual((self.work / "results_jit_unit_test1.log").read_text(), "sample FAILED\n")
        self.assertEqual(output.splitlines()[-1], "1 0 0 0")


if __name__ == "__main__":
    unittest.main()
