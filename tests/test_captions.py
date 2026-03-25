"""Tests for caption generation."""

import pytest

from wildworld.data.synthetic import SyntheticDataGenerator
from wildworld.data.captions import CaptionGenerator


class TestCaptionGenerator:
    def test_action_captions(self):
        gen = SyntheticDataGenerator(seed=42)
        sample = gen.generate_sample(num_frames=100)
        cap_gen = CaptionGenerator(mode="template")
        captions = cap_gen.generate_action_captions(sample)
        assert len(captions) >= 1
        for c in captions:
            assert len(c.caption) > 0
            assert c.category in ("movement", "fast_displacement", "attack")

    def test_sample_caption(self):
        gen = SyntheticDataGenerator(seed=42)
        sample = gen.generate_sample(num_frames=100)
        cap_gen = CaptionGenerator(mode="template")
        caption = cap_gen.generate_sample_caption(sample)
        assert isinstance(caption, str)
        assert len(caption) > 20

    def test_annotate_sample(self):
        gen = SyntheticDataGenerator(seed=42)
        sample = gen.generate_sample(num_frames=100)
        cap_gen = CaptionGenerator(mode="template")
        cap_gen.annotate_sample(sample)
        assert sample.caption != ""
        assert len(sample.action_captions) > 0
        for ac in sample.action_captions:
            assert "caption" in ac
            assert "category" in ac
