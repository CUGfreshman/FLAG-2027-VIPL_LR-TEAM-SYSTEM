import unittest
from unittest.mock import patch

import numpy as np

from flag2027.cca import data


class VoxRecipeTest(unittest.TestCase):
    def run_selection(self, branch, count, zero_count=0, *, index_key='union_index'):
        rows = [{'union_index': 'synthetic'}] * (count - zero_count)
        rows.extend([{index_key: '104443'}] * zero_count)

        def prototypes(features, manifest, selected_branch, *, domain):
            self.assertEqual(selected_branch, branch)
            if domain == 'competition':
                self.assertEqual((features, manifest), ('english.npz', 'english.csv'))
                return {'identities': np.arange(198), 'identity_weights': np.full(198, 10.)}
            self.assertEqual(domain, 'vox')
            self.assertEqual((features, manifest), ('vox.npz', 'vox.csv'))
            return {'identities': np.arange(5860), 'identity_weights': np.ones(5860)}

        with patch.object(data, 'read_rows', return_value=rows), patch.object(
                data, 'identity_prototypes', side_effect=prototypes):
            return data.separate_domain_prototypes(
                'vox.npz', 'vox.csv', 'english.npz', 'english.csv', branch)

    def test_every_branch_accepts_the_unified_selection(self):
        for branch in data.BRANCH_VIEWS:
            with self.subTest(branch=branch):
                weights = self.run_selection(branch, 117193)['identity_weights']
                np.testing.assert_array_equal(weights, [10.] * 198 + [1.] * 5860)

    def test_facenet_wespeaker_accepts_the_released_selection(self):
        result = self.run_selection('facenet_wespeaker', 117194, 1)
        self.assertEqual(len(result['identities']), 6058)

    def test_other_branches_reject_the_released_selection(self):
        for branch in data.BRANCH_VIEWS:
            if branch != 'facenet_wespeaker':
                with self.subTest(branch=branch):
                    with self.assertRaisesRegex(ValueError, '117,193.*117,194'):
                        self.run_selection(branch, 117194, 1)

    def test_unified_selection_rejects_the_zero_audio_row(self):
        for branch in data.BRANCH_VIEWS:
            with self.subTest(branch=branch):
                with self.assertRaisesRegex(ValueError, '117,193.*exclude.*104443'):
                    self.run_selection(branch, 117193, 1, index_key='original_union_index')

    def test_released_selection_requires_the_zero_audio_row_exactly_once(self):
        for zero_count in (0, 2):
            with self.subTest(zero_count=zero_count):
                with self.assertRaisesRegex(ValueError, '117,194.*104443.*exactly once'):
                    self.run_selection('facenet_wespeaker', 117194, zero_count)

    def test_wrong_count_lists_accepted_sizes(self):
        for branch in data.BRANCH_VIEWS:
            with self.subTest(branch=branch):
                with self.assertRaises(ValueError) as error:
                    self.run_selection(branch, 117192)
                expected = ('117,193 or 117,194' if branch == 'facenet_wespeaker' else '117,193')
                self.assertIn(f'{branch} expects {expected} Vox training rows', str(error.exception))
