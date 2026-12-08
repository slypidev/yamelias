import re
import tempfile
import unittest
from pathlib import Path

from yamelias.core.config import load_and_validate_config


class TestReadmeYamlReference(unittest.TestCase):
    def test_readme_annotated_yaml_validates_against_pydantic_schema(self):
        readme_path = Path(__file__).resolve().parents[2] / "README.md"
        text = readme_path.read_text(encoding="utf-8")
        match = re.search(r"```yaml\r?\n(.*?)\r?\n```", text, flags=re.DOTALL)
        self.assertIsNotNone(match, "Expected a ```yaml block in README.md")
        assert match is not None

        with tempfile.TemporaryDirectory() as tmp:
            cfg_file = Path(tmp) / "readme_example.yml"
            cfg_file.write_text(match.group(1), encoding="utf-8")
            cfg = load_and_validate_config(cfg_file, check_files=False)
            self.assertEqual(cfg.storage.backend, "sqlite")
            self.assertEqual(cfg.colab.drive_root, "MyDrive/yamelias")
            self.assertEqual(cfg.classification.balance_scope, "train_only")
            self.assertIn("logreg", cfg.classification.models)


if __name__ == "__main__":
    unittest.main()
