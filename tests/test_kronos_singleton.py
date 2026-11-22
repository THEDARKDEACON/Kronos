"""Tests for Kronos model singleton."""

from unittest.mock import patch

from strategy.kronos_alpha import clear_kronos_generator_cache, get_kronos_generator


def test_kronos_generator_singleton():
    clear_kronos_generator_cache()
    with patch("strategy.kronos_alpha.KronosAlphaGenerator") as mock_cls:
        mock_cls.return_value.model_size = "small"
        gen1 = get_kronos_generator(model_size="small", max_context=512)
        gen2 = get_kronos_generator(model_size="small", max_context=512)
        assert gen1 is gen2
        mock_cls.assert_called_once()
