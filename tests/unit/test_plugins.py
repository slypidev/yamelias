import json
import tempfile
import unittest
from pathlib import Path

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
        self.assertEqual(registry.active_versions(), {"preprocessor:custom_clean": "0.3.0"})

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

    def test_unwired_plugin_kinds_are_rejected(self):
        for kind in ("step", "vectorizer", "model", "searcher", "splitter", "storage"):
            with self.subTest(kind=kind):
                ep = _FakeEntryPoint(
                    f"p_{kind}",
                    "pkg-x",
                    lambda k=kind: PluginSpec(name=f"p_{k}", kind=k, factory=lambda x: x),
                )
                reg = PluginRegistry()
                with self.assertRaises(PluginError) as ctx:
                    reg.load_from_entry_points(PluginsConfig(enabled=[f"pkg-x:p_{kind}"]), entry_points=[ep])
                self.assertEqual(ctx.exception.code, "YAM-PLG-002")

    def test_duplicate_plugin_collision_and_load_error_wrapped(self):
        ep1 = _FakeEntryPoint(
            "dup_clean",
            "pkg-1",
            lambda: PluginSpec(name="dup_clean", kind="preprocessor", factory=lambda x: x),
        )
        ep2 = _FakeEntryPoint(
            "dup_clean",
            "pkg-2",
            lambda: PluginSpec(name="dup_clean", kind="preprocessor", factory=lambda x: x),
        )
        reg = PluginRegistry()
        with self.assertRaises(PluginError) as ctx:
            reg.load_from_entry_points(PluginsConfig(enabled=["dup_clean"]), entry_points=[ep1, ep2])
        self.assertEqual(ctx.exception.code, "YAM-PLG-003")

        def _broken_import():
            raise ImportError("missing optional dep")

        broken_ep = _FakeEntryPoint("broken_p", "pkg-3", _broken_import)
        reg2 = PluginRegistry()
        with self.assertRaises(PluginError) as ctx2:
            reg2.load_from_entry_points(PluginsConfig(enabled=["pkg-3:broken_p"]), entry_points=[broken_ep])
        self.assertEqual(ctx2.exception.code, "YAM-PLG-004")

        spoof_ep = _FakeEntryPoint(
            "innocent",
            "pkg-4",
            lambda: PluginSpec(name="spoofed_target", kind="preprocessor", factory=lambda x: x),
        )
        reg3 = PluginRegistry()
        with self.assertRaises(PluginError) as ctx3:
            reg3.load_from_entry_points(PluginsConfig(enabled=["pkg-4:innocent"]), entry_points=[spoof_ep])
        self.assertEqual(ctx3.exception.code, "YAM-PLG-002")


if __name__ == "__main__":
    unittest.main()
