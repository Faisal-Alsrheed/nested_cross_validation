"""Comprehensive behavioral tests for the nested cross-validation loops.

These tests complement ``test_folds.py`` by exercising the structural
guarantees, mathematical invariants, edge cases and the nested
outer/inner composition of ``uniform_loop`` and ``get_fold_indices``.
"""
import types
import unittest
import warnings

from nested_cross_validation.loops import uniform_loop, get_fold_indices


# A few hand-verified scenarios used across several tests.
# Each entry: (start, end, num_folds, split_ratio, expected_folds)
KNOWN_SCENARIOS = [
    (0, 99, 5, 4, [([0, 44], [45, 55]), ([11, 55], [56, 66]),
                   ([22, 66], [67, 77]), ([33, 77], [78, 88]),
                   ([44, 88], [89, 99])]),
    (0, 49, 4, 2, [([0, 17], [18, 25]), ([8, 25], [26, 33]),
                   ([16, 33], [34, 41]), ([24, 41], [42, 49])]),
    (10, 29, 2, 1, [([10, 17], [18, 23]), ([16, 23], [24, 29])]),
    (22, 66, 2, 1, [([22, 36], [37, 51]), ([37, 51], [52, 66])]),
]


class UniformLoopStructureTests(unittest.TestCase):

    def test_returns_lazy_generator(self):
        result = uniform_loop(0, 99, 5, 4)
        self.assertIsInstance(result, types.GeneratorType)

    def test_each_item_is_pair_of_int_pairs(self):
        for trn, tst in uniform_loop(0, 99, 5, 4):
            for window in (trn, tst):
                self.assertIsInstance(window, list)
                self.assertEqual(len(window), 2)
                self.assertTrue(all(isinstance(v, int) for v in window))

    def test_yields_requested_number_of_folds(self):
        for start, end, n_folds, ratio, _ in KNOWN_SCENARIOS:
            with self.subTest(folds=n_folds, ratio=ratio):
                self.assertEqual(len(list(uniform_loop(start, end,
                                                       n_folds, ratio))),
                                 n_folds)


class UniformLoopExactValueTests(unittest.TestCase):

    def test_known_scenarios_match_exactly(self):
        for start, end, n_folds, ratio, expected in KNOWN_SCENARIOS:
            with self.subTest(start=start, end=end, folds=n_folds, ratio=ratio):
                self.assertEqual(list(uniform_loop(start, end, n_folds, ratio)),
                                 expected)


class UniformLoopInvariantTests(unittest.TestCase):
    """Mathematical properties that should hold for any valid configuration."""

    def _configs(self):
        return [(0, 99, 5, 4), (0, 49, 4, 2), (10, 29, 2, 1),
                (0, 199, 10, 3), (5, 104, 4, 4)]

    def test_train_window_precedes_test_window(self):
        for start, end, n_folds, ratio in self._configs():
            with self.subTest(cfg=(start, end, n_folds, ratio)):
                for trn, tst in uniform_loop(start, end, n_folds, ratio):
                    self.assertLess(trn[1], tst[0])

    def test_no_gap_between_train_and_test(self):
        for start, end, n_folds, ratio in self._configs():
            with self.subTest(cfg=(start, end, n_folds, ratio)):
                for trn, tst in uniform_loop(start, end, n_folds, ratio):
                    self.assertEqual(trn[1] + 1, tst[0])

    def test_constant_test_size_matches_formula(self):
        for start, end, n_folds, ratio in self._configs():
            with self.subTest(cfg=(start, end, n_folds, ratio)):
                num_samples = end - start + 1
                expected_test_size = num_samples // (n_folds + ratio)
                sizes = {tst[1] - tst[0] + 1
                         for _, tst in uniform_loop(start, end, n_folds, ratio)}
                self.assertEqual(sizes, {expected_test_size})

    def test_constant_train_size(self):
        for start, end, n_folds, ratio in self._configs():
            with self.subTest(cfg=(start, end, n_folds, ratio)):
                sizes = {trn[1] - trn[0] + 1
                         for trn, _ in uniform_loop(start, end, n_folds, ratio)}
                self.assertEqual(len(sizes), 1)

    def test_uniform_shift_equals_test_size(self):
        for start, end, n_folds, ratio in self._configs():
            with self.subTest(cfg=(start, end, n_folds, ratio)):
                folds = list(uniform_loop(start, end, n_folds, ratio))
                test_size = folds[0][1][1] - folds[0][1][0] + 1
                for prev, curr in zip(folds, folds[1:]):
                    self.assertEqual(curr[0][0] - prev[0][0], test_size)

    def test_test_windows_are_contiguous(self):
        for start, end, n_folds, ratio in self._configs():
            with self.subTest(cfg=(start, end, n_folds, ratio)):
                folds = list(uniform_loop(start, end, n_folds, ratio))
                for prev, curr in zip(folds, folds[1:]):
                    self.assertEqual(prev[1][1] + 1, curr[1][0])

    def test_first_train_starts_at_start(self):
        for start, end, n_folds, ratio in self._configs():
            with self.subTest(cfg=(start, end, n_folds, ratio)):
                first_trn, _ = next(uniform_loop(start, end, n_folds, ratio))
                self.assertEqual(first_trn[0], start)

    def test_last_test_ends_at_end(self):
        for start, end, n_folds, ratio in self._configs():
            with self.subTest(cfg=(start, end, n_folds, ratio)):
                folds = list(uniform_loop(start, end, n_folds, ratio))
                self.assertEqual(folds[-1][1][1], end)

    def test_larger_split_ratio_yields_smaller_test_size(self):
        small = list(uniform_loop(0, 999, 5, 1))[0]
        large = list(uniform_loop(0, 999, 5, 9))[0]
        small_test = small[1][1] - small[1][0] + 1
        large_test = large[1][1] - large[1][0] + 1
        self.assertGreater(small_test, large_test)


class UniformLoopEdgeCaseTests(unittest.TestCase):

    def test_single_fold(self):
        folds = list(uniform_loop(0, 99, 1, 4))
        self.assertEqual(len(folds), 1)
        self.assertEqual(folds[0][0][0], 0)

    def test_small_sample_warns_and_forces_unit_test_size(self):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            folds = list(uniform_loop(0, 3, 3, 4))
        self.assertTrue(any(issubclass(w.category, UserWarning)
                            for w in caught))
        for _, tst in folds:
            self.assertEqual(tst[1] - tst[0] + 1, 1)

    def test_negative_train_size_raises(self):
        # num_samples is tiny relative to num_folds: test_size collapses to 1
        # and num_folds * 1 exceeds the available samples.
        with self.assertRaises(ValueError):
            list(uniform_loop(0, 4, 10, 1))

    def test_negative_indices_offset(self):
        # Loop should work with a negative starting index too.
        folds = list(uniform_loop(-50, 49, 5, 4))
        self.assertEqual(folds[0][0][0], -50)
        self.assertEqual(folds[-1][1][1], 49)


class GetFoldIndicesTests(unittest.TestCase):

    def test_returns_lazy_generator(self):
        self.assertIsInstance(get_fold_indices(100, 5, 4, 2, 1),
                              types.GeneratorType)

    def test_emits_outer_then_inner_block_counts(self):
        n_outer, n_inner = 5, 2
        items = list(get_fold_indices(100, n_outer, 4, n_inner, 1))
        self.assertEqual(len(items), n_outer * (1 + n_inner))

    def test_full_sequence_matches_readme_example(self):
        expected = [
            ([0, 44], [45, 55]),
            ([0, 14], [15, 29]), ([15, 29], [30, 44]),
            ([11, 55], [56, 66]),
            ([11, 25], [26, 40]), ([26, 40], [41, 55]),
            ([22, 66], [67, 77]),
            ([22, 36], [37, 51]), ([37, 51], [52, 66]),
            ([33, 77], [78, 88]),
            ([33, 47], [48, 62]), ([48, 62], [63, 77]),
            ([44, 88], [89, 99]),
            ([44, 58], [59, 73]), ([59, 73], [74, 88]),
        ]
        self.assertEqual(list(get_fold_indices(100, 5, 4, 2, 1)), expected)

    def test_inner_folds_lie_within_their_outer_train_window(self):
        n_outer, n_inner = 5, 2
        items = list(get_fold_indices(100, n_outer, 4, n_inner, 1))
        idx = 0
        for _ in range(n_outer):
            outer_trn, _ = items[idx]
            idx += 1
            for _ in range(n_inner):
                inner_trn, inner_tst = items[idx]
                idx += 1
                self.assertGreaterEqual(inner_trn[0], outer_trn[0])
                self.assertLessEqual(inner_tst[1], outer_trn[1])
                self.assertLess(inner_trn[1], inner_tst[0])


if __name__ == '__main__':
    unittest.main()
