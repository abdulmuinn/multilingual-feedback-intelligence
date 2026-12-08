"""Regression tests for environment-profile selection (no ML imports required)."""
import io
import unittest
from contextlib import redirect_stdout
from unittest.mock import patch

import check_environment as env


class EnvironmentProfileTests(unittest.TestCase):
    def run_check(self, profile, missing=()):
        output = io.StringIO()
        with patch.object(env, "check_import", side_effect=lambda m, d: d not in missing) as imports, \
             patch.object(env, "check_core_functions", return_value=[]), \
             patch.object(env, "check_transformer_functions", return_value=[]) as transformer, \
             redirect_stdout(output):
            status = env.main(["--profile", profile])
        return status, output.getvalue(), {call.args[1] for call in imports.call_args_list}, transformer.called

    def test_core_excludes_optional_tracks(self):
        status, output, packages, transformer = self.run_check("core", ("torch", "xgboost"))
        self.assertEqual(status, 0)
        self.assertIn("CORE ENVIRONMENT READY", output)
        self.assertNotIn("torch", packages)
        self.assertNotIn("xgboost", packages)
        self.assertFalse(transformer)

    def test_eda_requires_notebook_packages(self):
        status, output, packages, transformer = self.run_check("eda", ("ipykernel",))
        self.assertEqual(status, 1)
        self.assertIn("requirements-eda.txt", output)
        self.assertIn("matplotlib", packages)
        self.assertFalse(transformer)

    def test_transformer_requires_torch(self):
        status, output, packages, transformer = self.run_check("transformer", ("torch",))
        self.assertEqual(status, 1)
        self.assertIn("requirements-transformers.txt", output)
        self.assertIn("torch", packages)
        self.assertNotIn("xgboost", packages)
        self.assertTrue(transformer)

    def test_boosting_requires_libraries_only_in_that_track(self):
        status, output, packages, transformer = self.run_check("boosting", ("catboost",))
        self.assertEqual(status, 1)
        self.assertIn("requirements-optional.txt", output)
        self.assertIn("catboost", packages)
        self.assertNotIn("torch", packages)
        self.assertFalse(transformer)

    def test_all_combines_profiles(self):
        status, output, packages, transformer = self.run_check("all")
        self.assertEqual(status, 0)
        self.assertIn("torch", packages)
        self.assertIn("catboost", packages)
        self.assertTrue(transformer)

    def test_failed_core_function_returns_nonzero(self):
        with patch.object(env, "check_import", return_value=True), \
             patch.object(env, "check_core_functions", return_value=["functional test"]), \
             redirect_stdout(io.StringIO()):
            self.assertEqual(env.main([]), 1)


if __name__ == "__main__":
    unittest.main()
