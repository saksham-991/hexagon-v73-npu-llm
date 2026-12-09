"""Static + mocked-behaviour tests for the modal/kaggle/colab GPU launchers.

The launchers themselves need Modal/Kaggle/Colab + a GPU, so they are never
imported here (kaggle/colab execute at import). Instead this suite:
  * AST-parses the three files and bans shell strings / shell=True,
  * extracts each file's run_cmd() helper and exercises it against a fake
    subprocess module, asserting argv/check/cwd/quiet plumbing,
  * locks the shell-feature transforms (cwd=, check=False, DEVNULL, -j...).

    python3 -m unittest discover -s tests -v
"""
import ast
import os
import types
import unittest

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
LAUNCHERS = {
    "modal": os.path.join(ROOT, "modal", "train_heavy_modal.py"),
    "kaggle": os.path.join(ROOT, "kaggle", "npu-heavy-gpu.py"),
    "colab": os.path.join(ROOT, "colab", "train_heavy_colab.py"),
}


def _tree(path):
    with open(path) as f:
        src = f.read()
    return src, ast.parse(src)


def _find_helper(tree):
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == "run_cmd":
            return node
    raise AssertionError("run_cmd helper not found")


def _load_helper(path, fake_subprocess):
    _, tree = _tree(path)
    helper = _find_helper(tree)
    module = ast.Module(body=[helper], type_ignores=[])
    ns = {"subprocess": fake_subprocess}
    exec(compile(module, path, "exec"), ns)
    return ns["run_cmd"]


def _fake_subprocess():
    calls = []

    def run(argv, check=True, cwd=None, stdout=None):
        calls.append({"argv": argv, "check": check, "cwd": cwd, "stdout": stdout})

    fake = types.SimpleNamespace(run=run, DEVNULL="DEVNULL-SENTINEL")
    return fake, calls


def _run_cmd_calls(tree):
    out = []
    for node in ast.walk(tree):
        if (isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
                and node.func.id == "run_cmd"):
            out.append(node)
    return out


class TestNoShellAnywhere(unittest.TestCase):
    def test_no_shell_true_or_shell_strings(self):
        for name, path in LAUNCHERS.items():
            with open(path) as f:
                src = f.read()
            for banned in ("shell=True", "shell = True", "$(nproc)", "|| true"):
                self.assertNotIn(banned, src, f"{name}: found {banned!r}")
            _, tree = _tree(path)
            for node in ast.walk(tree):
                if isinstance(node, ast.Call):
                    for kw in node.keywords:
                        self.assertNotEqual(
                            kw.arg, "shell",
                            f"{name}:{node.lineno}: shell= kwarg present")
                    if (isinstance(node.func, ast.Name)
                            and node.func.id == "run_cmd"):
                        self.assertTrue(node.args, f"{name}:{node.lineno}: no argv")
                        self.assertIsInstance(
                            node.args[0], ast.List,
                            f"{name}:{node.lineno}: run_cmd arg is not an argv list")

    def test_j_uses_sched_getaffinity(self):
        for name, path in LAUNCHERS.items():
            with open(path) as f:
                src = f.read()
            self.assertIn("len(os.sched_getaffinity(0))", src, name)


class TestRunCmdHelper(unittest.TestCase):
    def test_helper_plumbing_in_each_launcher(self):
        for name, path in LAUNCHERS.items():
            fake, calls = _fake_subprocess()
            run_cmd = _load_helper(path, fake)
            run_cmd(["echo", "hi"])
            run_cmd(["false"], check=False)
            run_cmd(["git", "fetch"], cwd="repo")
            run_cmd(["cmake", "--build"], quiet=True)
            self.assertEqual(
                calls,
                [{"argv": ["echo", "hi"], "check": True, "cwd": None, "stdout": None},
                 {"argv": ["false"], "check": False, "cwd": None, "stdout": None},
                 {"argv": ["git", "fetch"], "check": True, "cwd": "repo", "stdout": None},
                 {"argv": ["cmake", "--build"], "check": True, "cwd": None,
                  "stdout": "DEVNULL-SENTINEL"}],
                name)


class TestTransformedCallSites(unittest.TestCase):
    def test_fetch_update_uses_cwd_repo(self):
        for name in ("kaggle", "colab"):
            _, tree = _tree(LAUNCHERS[name])
            cwds = []
            for call in _run_cmd_calls(tree):
                for kw in call.keywords:
                    if kw.arg == "cwd" and isinstance(kw.value, ast.Constant):
                        cwds.append(kw.value.value)
            self.assertIn("repo", cwds, name)

    def test_colab_zip_uses_cwd_out(self):
        _, tree = _tree(LAUNCHERS["colab"])
        cwds = [kw.value.value for call in _run_cmd_calls(tree)
                for kw in call.keywords
                if kw.arg == "cwd" and isinstance(kw.value, ast.Constant)]
        self.assertIn("out", cwds)

    def test_tolerated_failures_use_check_false(self):
        # tldr clone is best-effort in all three launchers (was `|| true`).
        for name, path in LAUNCHERS.items():
            _, tree = _tree(path)
            tolerated = 0
            for call in _run_cmd_calls(tree):
                first = call.args[0]
                words = [e.value for e in first.elts
                         if isinstance(e, ast.Constant)]
                if words[:1] == ["git"] and any("tldr" in w for w in words):
                    kws = {kw.arg: kw.value for kw in call.keywords}
                    if isinstance(kws.get("check"), ast.Constant) \
                            and kws["check"].value is False:
                        tolerated += 1
            self.assertEqual(tolerated, 1, f"{name}: tldr clone must be check=False")


if __name__ == "__main__":
    unittest.main()
