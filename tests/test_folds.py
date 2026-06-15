import unittest
import warnings

from nested_cross_validation.loops import uniform_loop, get_fold_indices


class NCVTestCases(unittest.TestCase):

    def test_uniform_outer_loop(self):
        inds = list(uniform_loop(0, 99, 5, 4))
        expected_inds = [([0, 44], [45, 55]), ([11, 55], [56, 66]),
                         ([22, 66], [67, 77]), ([33, 77], [78, 88]),
                         ([44, 88], [89, 99])]
        self.assertEqual(inds, expected_inds)

    def test_uniform_inner_loop(self):
        inds = list(uniform_loop(22, 66, 2, 1))
        expected_inds = [([22, 36], [37, 51]), ([37, 51], [52, 66])]
        self.assertEqual(inds, expected_inds)

    def test_num_folds_matches_requested(self):
        inds = list(uniform_loop(0, 99, 5, 4))
        self.assertEqual(len(inds), 5)

    def test_train_precedes_test(self):
        for trn, tst in uniform_loop(0, 99, 5, 4):
            # chronological order: train window ends before the test window
            self.assertLess(trn[1], tst[0])

    def test_nested_fold_indices(self):
        gen = get_fold_indices(100, 5, 4, 2, 1)
        trn_outer, tst_outer = next(gen)
        self.assertEqual((trn_outer, tst_outer), ([0, 44], [45, 55]))
        # inner folds are drawn from inside the outer train window
        trn_inner, tst_inner = next(gen)
        self.assertEqual((trn_inner, tst_inner), ([0, 14], [15, 29]))

    def test_start_after_end_raises(self):
        with self.assertRaises(ValueError):
            list(uniform_loop(50, 10, 5, 4))

    def test_non_positive_num_folds_raises(self):
        with self.assertRaises(ValueError):
            list(uniform_loop(0, 99, 0, 4))

    def test_negative_split_ratio_raises(self):
        with self.assertRaises(ValueError):
            list(uniform_loop(0, 99, 5, -1))

    def test_too_many_folds_raises(self):
        with self.assertRaises(ValueError):
            list(uniform_loop(0, 9, 20, 1))

    def test_small_sample_warns_and_uses_unit_test_size(self):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            inds = list(uniform_loop(0, 9, 8, 4))
        self.assertTrue(any(issubclass(w.category, UserWarning)
                            for w in caught))
        for trn, tst in inds:
            self.assertEqual(tst[1] - tst[0] + 1, 1)


if __name__ == '__main__':
    unittest.main()