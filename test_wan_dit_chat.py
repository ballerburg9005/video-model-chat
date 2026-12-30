import math
import unittest
from dataclasses import replace

from wan_dit_chat import Settings, MODEL_PATTERNS, prompt_set, shifted_schedule, summarize


class WanMathTests(unittest.TestCase):
    def test_geometry(self):
        s = Settings()
        s.validate()
        self.assertEqual(s.latent_shape, (1, 48, 9, 20, 32))
        self.assertEqual(s.patch_tokens, 1440)

    def test_geometry_limits(self):
        for s in (Settings(height=321), Settings(frames=32), Settings(width=1920),
                  Settings(seeds=(1, 1)), Settings(sigmas=(1.0,)), Settings(steps=1)):
            with self.subTest(s=s), self.assertRaises(ValueError):
                s.validate()

    def test_schedule(self):
        ts = shifted_schedule(16, 5)
        self.assertEqual((len(ts), ts[0], ts[-1]), (17, 1, 0))
        self.assertTrue(all(a > b for a, b in zip(ts, ts[1:])))
        self.assertAlmostEqual(ts[8], 5/6)

    def test_neutral_setup_does_not_contain_candidates(self):
        ps = prompt_set('Neutral setup.', ['red', 'blue'])
        self.assertEqual(ps[:2], ['', 'Neutral setup.'])
        self.assertIn('red', ps[2])
        self.assertNotIn('blue', ps[2])

    def test_invalid_candidates(self):
        for cs in (['red'], ['red', 'RED'], ['red', ''], ['a'] * 9):
            with self.assertRaises(ValueError):
                prompt_set('Scene', cs)

    def test_ranking(self):
        r = summarize(['a', 'b'], [[0.8, 1.2], [0.9, 1.0], [1.01, 1.0]], Settings())
        self.assertEqual(r['answer'], 'a')
        self.assertAlmostEqual(r['seed_agreement'], 2/3)
        self.assertGreater(r['margin'], 0.005)

    def test_permutation(self):
        r = summarize(['a', 'b'], [[0.8, 1.2], [0.9, 1.0]], Settings())
        q = summarize(['b', 'a'], [[1.2, 0.8], [1.0, 0.9]], Settings())
        self.assertEqual(r, q)

    def test_abstain_near_tie(self):
        r = summarize(['a', 'b'], [[1.0, 1.001]] * 3, Settings())
        self.assertTrue(r['abstained'])
        self.assertIsNone(r['answer'])

    def test_abstain_seed_disagreement(self):
        r = summarize(['a', 'b'], [[0.5, 1], [1.01, 1], [1.01, 1]], Settings())
        self.assertTrue(r['abstained'])

    def test_tied_votes_and_nonfinite(self):
        r = summarize(['a', 'b'], [[1, 1]] * 3, replace(Settings(), min_margin=0))
        self.assertTrue(r['abstained'])
        with self.assertRaises(ValueError):
            summarize(['a', 'b'], [[math.nan, 1]], Settings())

    def test_no_vae_download(self):
        self.assertFalse(any('vae' in p.lower() for p in MODEL_PATTERNS))
        self.assertTrue(any(p == 'transformer/*.safetensors' for p in MODEL_PATTERNS))


if __name__ == '__main__':
    unittest.main()
