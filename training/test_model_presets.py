import unittest

from model_presets import (
    PRESETS, estimate_parameter_count, estimate_training_memory, get_preset,
    preset_summary,
)


class ModelPresetTests(unittest.TestCase):
    def test_all_presets_build_valid_transformer_configs(self):
        for name, preset in PRESETS.items():
            with self.subTest(name=name):
                config = preset.config()
                self.assertEqual(config.width % config.heads, 0)
                self.assertGreater(config.context_length, 0)

    def test_large_preset_is_large_without_allocating_model_weights(self):
        preset = get_preset("large")
        count = estimate_parameter_count(preset)
        self.assertGreater(count, 1_000_000_000)
        self.assertEqual(preset.config().width, 2048)
        self.assertEqual(preset.config().layers, 24)

    def test_parameter_estimate_matches_small_instantiated_model(self):
        import torch
        from nova_transformer import NOVATransformer
        preset = get_preset("tiny")
        model = NOVATransformer(preset.config())
        self.assertEqual(estimate_parameter_count(preset), model.parameter_count())

    def test_memory_report_is_explicitly_lower_bound(self):
        report = estimate_training_memory(get_preset("large"))
        self.assertGreater(report["model_and_optimizer_lower_bound_gib"], 10)
        self.assertIn("not a device-fit guarantee", report["warning"])

    def test_invalid_memory_precision_is_rejected(self):
        with self.assertRaises(ValueError):
            estimate_training_memory(get_preset("tiny"), bytes_per_parameter=0)

    def test_unknown_preset_is_rejected(self):
        with self.assertRaises(ValueError):
            get_preset("fantasy")

    def test_summary_contains_architecture_and_size(self):
        summary = preset_summary("large")
        self.assertEqual(summary["name"], "large")
        self.assertIn("parameters", summary)


if __name__ == "__main__":
    unittest.main()
