# Copyright (C) 2025-now yui-mhcp project author. All rights reserved.
# Licenced under the Affero GPL v3 Licence (the "Licence").
# you may not use this file except in compliance with the License.
# See the "LICENCE" file at the root of the directory for the licence information.
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

""" The saving of the predictions of a detector. No model is built nor downloaded : the callbacks of a bare
``BaseDetector`` are applied on a synthetic image and its boxes. """

import os

import numpy as np
import pytest

from utils import load_json
from models.detection.base_detector import BaseDetector


@pytest.fixture
def detector():
    detector = object.__new__(BaseDetector)
    detector.__dict__['labels'] = ['cat']
    return detector


@pytest.mark.cv2
def test_the_predictions_are_saved(detector, tmp_path):
    directory = str(tmp_path)
    predicted, callbacks = detector.get_inference_callbacks(save = True, directory = directory)
    assert predicted == {}

    infos  = {
        'filename'  : None,
        'image'     : np.zeros((32, 32, 3), dtype = np.uint8),
        'boxes'     : {
            'boxes'     : np.array([[0.1, 0.1, 0.5, 0.5]], dtype = np.float32),
            'labels'    : np.array([0]),
            'scores'    : np.array([0.9], dtype = np.float32),
            'format'    : 'xyxy'
        }
    }
    detector._finalize_predictions(infos, callbacks = callbacks, predicted = predicted)
    for callback in callbacks: callback.join()

    (filename, saved), = load_json(os.path.join(directory, 'map.json')).items()
    assert os.path.exists(filename) and os.path.dirname(filename) == os.path.join(directory, 'images')
    assert os.path.exists(saved['detected'])

    # the next prediction finds the saved ones
    predicted, _ = detector.get_inference_callbacks(save = True, directory = directory)
    assert list(predicted) == [filename]
