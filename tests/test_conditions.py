import unittest

from eurosat.experiments.conditions import build_conditions


class ConditionTests(unittest.TestCase):
    def test_sweep_conditions_match_the_track_conditions_they_duplicate(self):
        """The condition is part of the result cache key, so it must not depend on which track added it."""
        sweep_only = {condition.name: condition for condition, _ in build_conditions([1], True, [1])}
        all_tracks = {condition.name: condition for condition, _ in build_conditions([1, 2, 3], True, [1])}
        for name in ['repeat-2', 'repeat-9', 'flip', 'blur']:
            self.assertEqual(sweep_only[name], all_tracks[name])
        self.assertEqual(sweep_only['repeat-3'].track, 'sweep')
        self.assertEqual(sweep_only['blur-8'].track, 'sweep')


if __name__ == '__main__':
    unittest.main()
