import importlib
import sys
import unittest


class TestCliVersion(unittest.TestCase):
    def tearDown(self):
        for module_name in [
            "paper_agent",
            "paper_agent.paper_agent",
            "paper_agent.high_level",
            "paper_agent.doclayout",
        ]:
            sys.modules.pop(module_name, None)

    def test_importing_package_does_not_eagerly_load_translation_pipeline(self):
        pkg = importlib.import_module("paper_agent")

        self.assertEqual(pkg.__version__, "1.9.11")
        self.assertNotIn("paper_agent.high_level", sys.modules)

    def test_version_flag_exits_before_loading_heavy_modules(self):
        cli = importlib.import_module("paper_agent.paper_agent")

        self.assertNotIn("paper_agent.high_level", sys.modules)
        self.assertNotIn("paper_agent.doclayout", sys.modules)

        with self.assertRaises(SystemExit) as exit_context:
            cli.main(["-v"])

        self.assertEqual(exit_context.exception.code, 0)
        self.assertNotIn("paper_agent.high_level", sys.modules)
        self.assertNotIn("paper_agent.doclayout", sys.modules)


def test_summarize_cli_keeps_unset_model_options_empty(monkeypatch):
    cli = importlib.import_module("paper_agent.paper_agent")
    from paper_agent.config import ConfigManager

    captured = {}
    monkeypatch.setattr(ConfigManager, "custome_config", classmethod(lambda cls, path: None))
    monkeypatch.setattr(
        ConfigManager,
        "get",
        classmethod(lambda cls, key, default=None: None if key.startswith("CODEX_") else default),
    )

    def fake_summarize(file, output, *, pages, summary_language, codex_envs, max_assets, progress):
        captured.update(codex_envs)
        return "out.docx"

    from paper_agent.harness import workflow

    monkeypatch.setattr(workflow, "summarize_paper", fake_summarize)

    assert cli.main(["summarize", "paper.pdf", "--config", "config.local.json"]) == 0
    assert captured["CODEX_WIRE_API"] == ""
    assert captured["CODEX_PROXY"] == ""
    assert captured["CODEX_USE_PROXY"] == ""


if __name__ == "__main__":
    unittest.main()
