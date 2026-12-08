import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from yamelias.core.config import PipelineConfig, PluginsConfig
from yamelias.core.errors import PluginError
from yamelias.core.manifest import write_manifest
from yamelias.core.plugins import PluginRegistry, PluginSpec


class _FakeDist:
    def __init__(self, name: str, version: str = "1.0.0") -> None:
        self.name = name
        self.version = version


class _FakeEntryPoint:
    def __init__(self, name: str, dist_name: str, loader, version: str = "1.0.0") -> None:
        self.name = name
        self.dist = _FakeDist(dist_name, version)
        self._loader = loader
        self.loaded = False

    def load(self):
        self.loaded = True
        return self._loader()


class TestPluginRegistry(unittest.TestCase):
    def test_unapproved_entry_point_is_never_loaded(self):
        def _boom():
            raise AssertionError("Security violation: unapproved entry point was loaded!")

        evil_ep = _FakeEntryPoint("evil_plugin", "evil-pkg", _boom)
        good_ep = _FakeEntryPoint(
            "custom_clean",
            "acme-yamelias",
            lambda: PluginSpec(
                name="custom_clean",
                kind="preprocessor",
                factory=lambda text: text.replace("foo", "bar"),
                version="0.3.0",
            ),
            version="0.3.0",
        )

        registry = PluginRegistry()
        cfg = PluginsConfig(enabled=["acme-yamelias:custom_clean"], disabled=[], required=["custom_clean"])
        loaded = registry.load_from_entry_points(cfg, entry_points=[evil_ep, good_ep])

        self.assertFalse(evil_ep.loaded)
        self.assertTrue(good_ep.loaded)
        self.assertEqual(len(loaded), 1)
        spec = registry.get("preprocessor", "custom_clean")
        self.assertEqual(spec.factory("foo baz"), "bar baz")
        self.assertEqual(registry.active_versions(), {"custom_clean": "0.3.0"})

    def test_disabled_overrides_enabled_and_required_missing_raises(self):
        good_ep = _FakeEntryPoint(
            "my_model",
            "pkg-a",
            lambda: PluginSpec(name="my_model", kind="model", factory=lambda: None, version="1.2.0"),
        )
        registry = PluginRegistry()
        cfg = PluginsConfig(
            enabled=["pkg-a:my_model"],
            disabled=["my_model"],
            required=["my_model"],
        )
        with self.assertRaises(PluginError) as ctx:
            registry.load_from_entry_points(cfg, entry_points=[good_ep])
        self.assertFalse(good_ep.loaded)
        self.assertEqual(ctx.exception.code, "YAM-PLG-001")

    def test_invalid_plugin_kind_rejected_and_manifest_records_plugins(self):
        bad_ep = _FakeEntryPoint(
            "weird",
            "pkg-b",
            lambda: PluginSpec(name="weird", kind="arbitrary_exec", factory=lambda: None),
        )
        registry = PluginRegistry()
        with self.assertRaises(PluginError) as ctx:
            registry.load_from_entry_points(PluginsConfig(enabled=["pkg-b:weird"]), entry_points=[bad_ep])
        self.assertEqual(ctx.exception.code, "YAM-PLG-002")

        with tempfile.TemporaryDirectory() as tmp:
            mpath = write_manifest(
                Path(tmp),
                config=PipelineConfig(),
                plugins={"custom_clean": "0.3.0"},
            )
            data = json.loads(mpath.read_text(encoding="utf-8"))
            self.assertEqual(data["plugins"], {"custom_clean": "0.3.0"})


if __name__ == "__main__":
    unittest.main()
