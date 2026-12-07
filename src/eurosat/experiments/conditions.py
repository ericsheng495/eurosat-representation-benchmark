"""What the few-shot classifier is trained on, per original support image.

  track 1   none            the original
  track 2   all             the original + one view from each of the 8 methods     control: repeat-9
  track 3   <method>        the original + one view from that method               control: repeat-2
  sweep     <method>-<v>    the original + v views from that method (1-shot only)  control: repeat-<v+1>

A "repeat-<n>" control copies each original n times: as many rows as its augmented partner, but no new pixels.
"none" always runs: every gain is measured against it on the same episodes.
"""
from dataclasses import dataclass

from ..config import AUGMENTATION_METHODS, DISTINCT_VIEWS, SWEEP_VIEWS


@dataclass(frozen=True)
class Condition:
    name: str
    track: str        # '1', '2', '3' or 'sweep'
    copies: int       # rows per original support image taken from the original itself
    views: tuple = ()  # ((method, view number), ...) rows added per original support image
    control: bool = False

    @property
    def rows(self):
        return self.copies + len(self.views)

    @property
    def methods(self):
        return sorted({method for method, _ in self.views})


def sweep_views(method):
    """Flip and rotation stop at their available operation counts, 2 and 3."""
    limit = DISTINCT_VIEWS.get(method)
    if limit is None:
        return list(SWEEP_VIEWS)
    return sorted({v for v in SWEEP_VIEWS if v <= limit} | {limit})


def augmented(method, views):
    """The original plus `views` views from one method. One view is track 3's condition for that method."""
    if views == 1:
        return Condition(method, '3', 1, ((method, 0),))
    return Condition(f'{method}-{views}', 'sweep', 1, tuple((method, view) for view in range(views)))


def repeat(rows):
    """The control for a condition with `rows` rows per support image: the original, `rows` times.

    repeat-2 and repeat-9 are the controls of tracks 3 and 2. The sweep reuses them, and a condition is part of
    the result cache key, so each must be the same object whichever part of the plan adds it.
    """
    track = {2: '3', 9: '2'}.get(rows, 'sweep')
    return Condition(f'repeat-{rows}', track, rows, control=True)


def build_conditions(tracks, view_sweep, shots):
    """[(Condition, shot budgets)] for one run, in a fixed order."""
    plan = {}

    def add(condition, condition_shots):
        previous = plan.get(condition.name, (condition, []))[1]
        plan[condition.name] = (condition, sorted(set(previous) | set(condition_shots)))

    add(Condition('none', '1', 1), shots)
    if 2 in tracks:
        add(Condition('all', '2', 1, tuple((method, 0) for method in AUGMENTATION_METHODS)), shots)
        add(repeat(9), shots)
    if 3 in tracks:
        for method in AUGMENTATION_METHODS:
            add(augmented(method, 1), shots)
        add(repeat(2), shots)
    if view_sweep and 1 in shots:
        for method in AUGMENTATION_METHODS:
            for views in sweep_views(method):
                add(augmented(method, views), [1])
                add(repeat(views + 1), [1])
    return list(plan.values())


def needed_views(plan):
    """{(method, view): shot budgets} whose augmented embeddings the plan needs."""
    needed = {}
    for condition, condition_shots in plan:
        for item in condition.views:
            needed.setdefault(item, set()).update(condition_shots)
    return {item: sorted(shots) for item, shots in sorted(needed.items())}
