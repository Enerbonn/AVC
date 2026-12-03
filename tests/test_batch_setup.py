import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np

from src.batch import consistent_crop_reference
from src.learning import Learning, validate_settings
from src.processing import process


class BatchSetupTests(unittest.TestCase):
    def crop(self, rois):
        capture = MagicMock()
        capture.read.return_value = (True, np.full((240, 400, 3), 245, np.uint8))
        metadata = dict(width=400, height=240, fps=10, frame_count=600, duration=60)
        with patch('src.batch.cv2.VideoCapture', return_value=capture), \
             patch('src.batch.suggest_roi', side_effect=rois), \
             patch('src.batch.presentation_content', return_value=True):
            result = consistent_crop_reference('source', metadata)
        self.assertEqual([call.args[1] for call in capture.set.call_args_list], [50, 100, 300])
        capture.release.assert_called_once()
        return result

    def test_crop_requires_agreement_across_timestamps(self):
        self.assertEqual(self.crop([[20, 20, 350, 200]] * 3)[0], [20, 20, 350, 200])
        self.assertEqual(self.crop([[20, 20, 350, 200], [90, 20, 200, 200], [20, 20, 350, 200]])[0], [0, 0, 400, 240])

    def test_individual_settings_survive_notebook_and_execution(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            sources = [root / 'one.mp4', root / 'two.mp4']
            for source in sources:
                source.write_bytes(b'input identity')
            job = Learning(root / 'jobs').prepare(dict(
                videos=list(map(str, sources)), settings={'exports': ['pdf']},
                video_settings=[{'sensitivity': 0}, {'sensitivity': 75}],
            ))
            config = json.loads((Path(job['folder']) / 'job.json').read_text(encoding='utf-8'))['config']
            overrides = [video['visual_settings'] for video in config['videos']]
            with patch('src.processing.duration', return_value=40), patch('src.processing.visuals') as visual:
                process(sources, root / 'results', validate_settings({'exports': ['pdf']}), visual_overrides=overrides)
            self.assertEqual([call.args[3]['sensitivity'] for call in visual.call_args_list], [0, 75])
            self.assertTrue(all(source.exists() for source in sources))
