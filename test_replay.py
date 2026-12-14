"""Regression checks using only the distributed outcomes and a synthetic image."""
from pathlib import Path
import json
import unittest

from PIL import Image
from protocol import mapbox, matched_crops, localization_input, score
from reproduce import run


class EvaluationTests(unittest.TestCase):
    def test_scores(self):
        path = Path(__file__).with_name('scores.json')
        results, groups = run(json.loads(path.read_text()))
        v = results['vstar']
        z = results['zoom']
        self.assertAlmostEqual(v['T1_Q3']['gain'][0], 7.85, places=2)
        self.assertAlmostEqual(z['T1_Q3']['gain'][0], 5.57, places=2)
        self.assertAlmostEqual(v['T2']['tight_minus_center'][0], 9.42, places=2)
        self.assertAlmostEqual(z['T3']['G896'][0], 9.95, places=2)
        self.assertAlmostEqual(v['T4_S2']['interaction'][0], 5.24, places=2)
        self.assertAlmostEqual(v['T5_Q3']['change'][0], -4.19, places=2)
        self.assertAlmostEqual(v['T5_S2']['change'][0], -11.52, places=2)
        self.assertEqual(groups['qwen']['valid']['difference'], 0)
        self.assertEqual(groups['smol']['missing']['difference'], -14)
        self.assertEqual(groups['smol']['valid']['difference'], -8)

    def test_image_paths(self):
        image = Image.new('RGB', (1600, 1200))
        canvas, prompt = localization_input(image, 'Where is the target?')
        self.assertIn('Where is the target?', prompt)
        self.assertTrue(1024 <= canvas.width * canvas.height // 784 <= 1152)
        n, p = matched_crops(image, (12, 18, 98, 123))
        self.assertEqual(n.size, p.size)
        self.assertEqual(max(n.size), 672)
        self.assertIsNone(mapbox('[]', (100, 100), image.size)[0])
        self.assertIsNone(mapbox('[100,0,101,50]', (100, 100), image.size)[0])
        self.assertEqual(mapbox('[10,20,30,40]', (100, 100), image.size)[0], [160,240,480,480])
        self.assertEqual(score(dict(answers=['A'], allowed='AB'), 'A'), 1)
        self.assertEqual(score(dict(answers=['A'], allowed='AB'), 'ABSTAIN'), 0)


if __name__ == '__main__':
    unittest.main()

