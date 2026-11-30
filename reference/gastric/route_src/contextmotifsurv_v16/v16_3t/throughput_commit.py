"""Two verified tiles share finite accounting, never a scientific transaction.

Each original intent and complete receipt is durable in original slot order.
An interruption can leave a valid committed prefix; resume uses those exact
receipts. Only the redundant progress snapshot is written once per pair.
"""
from pathlib import Path

from . import inference as science
from . import inference_parallel_lean as primary
from . import inference_parallel_spill_lean as spill

MAX_COMMIT_TILES = 2


def route_module(ctx):
    return spill if Path(getattr(ctx, 'bulk_root', ctx.data_root)) != Path(ctx.data_root) else primary


def validate_pair(ctx, items, verified, binding, runner_sha, attempt, checkpoint, first_replay):
    if not 1 <= len(items) <= MAX_COMMIT_TILES or len(verified) != len(items):
        raise ValueError('one or two independently verified tiles required')
    ordinals = [item['tile']['tile_ordinal'] for item in items]
    if (any(type(n) is not int or n < 0 for n in ordinals)
            or any(b != a + 4 for a, b in zip(ordinals, ordinals[1:]))
            or len({item['tile']['tile_id'] for item in items}) != len(items)
            or any(value.get('passed') is not True for value in verified)):
        raise ValueError('verification, unique tiles and consecutive frozen slot order required')
    if first_replay is not None and (len(items) != 1 or ordinals[0] != 0 or first_replay.get('passed') is not True):
        raise ValueError('first-tile replay is a separate synchronous commit')
    if ordinals[0] == 0 and first_replay is None:
        raise ValueError('first tile requires its successful original replay')
    if (checkpoint.get('wsi_id') != ctx.wsi_id or checkpoint.get('slot') != ordinals[0] % 4
            or checkpoint.get('runner_sha256') != runner_sha
            or checkpoint.get('last_tile_id') != items[-1]['tile']['tile_id']):
        raise ValueError('progress does not describe the exact committed pair')
    module = route_module(ctx)
    for item in items:
        module.tile_checkpoint_path(ctx, item['tile'], attempt)
    return module


class _PairPlan:
    def __init__(self, ctx, items, first_replay, *, attempt):
        module = route_module(ctx)
        if not 1 <= len(items) <= MAX_COMMIT_TILES:
            raise ValueError('finite pair plan required')
        ordinals = [item['tile']['tile_ordinal'] for item in items]
        if (any(type(n) is not int or n < 0 for n in ordinals)
                or any(b != a + 4 for a, b in zip(ordinals, ordinals[1:]))
                or (ordinals[0] == 0 and (len(items) != 1 or first_replay is None))):
            raise ValueError('pair plan must preserve the original slot and first-tile gate')
        plans = [module.TileWriteBudget(ctx,
                    module.tile_write_plan(ctx, item['tile'], item['table'], item['arrays'],
                                           first_replay if index == 0 else None, attempt=attempt),
                    tile=item['tile'], attempt=attempt)
                 for index, item in enumerate(items)]
        # Every individual plan passed the existing exact-path/owner/root tests.
        # The only shared destination permitted is this slot's one checkpoint.
        first = plans[0]
        self.__dict__.update(first.__dict__)
        self.plan = dict(first.plan)
        if hasattr(first, 'groups'):
            self.groups = dict(first.groups)
        progress = module.tile_checkpoint_path(ctx, items[0]['tile'], attempt)
        for plan in plans[1:]:
            if (plan.owner_pid, plan.owner_create_time) != (self.owner_pid, self.owner_create_time):
                raise ValueError('pair owner changed')
            for path, value in plan.plan.items():
                if path in self.plan:
                    if path != progress or value != self.plan[path]:
                        raise ValueError('overlapping scientific destinations in pair')
                else:
                    self.plan[path] = value
            for group, definition in getattr(plan, 'groups', {}).items():
                if group in self.groups and self.groups[group] != definition:
                    raise ValueError('physical root/category identity changed inside pair')
                self.groups[group] = definition
        self.maxima = {key:0 for key in first.maxima}
        for value in self.plan.values():
            key = value.get('group', value['category'])
            self.maxima[key] = self.maxima.get(key, 0) + value['charged_bound']


class PrimaryPairBudget(_PairPlan, primary.TileWriteBudget):
    pass


class SpillPairBudget(_PairPlan, spill.TileWriteBudget):
    pass


def commit_pair(ctx, items, binding, runner_sha, verified, *, attempt, checkpoint, first_replay=None):
    module = validate_pair(ctx, items, verified, binding, runner_sha, attempt, checkpoint, first_replay)
    cls = SpillPairBudget if module is spill else PrimaryPairBudget
    intents = [module.verified_intent(ctx, item['tile'], item['table'], item['arrays'], binding, runner_sha,
                                    value, first_replay if index == 0 else None)
               for index, (item, value) in enumerate(zip(items, verified))]
    receipts = []
    with cls(ctx, items, first_replay, attempt=attempt) as writer:
        for index, (item, value, intent) in enumerate(zip(items, verified, intents)):
            module.json_artifact(writer, module.intent_path(ctx, item['tile']), intent)
            receipts.append(science.save_tile(writer, item['tile'], item['table'], item['arrays'], binding,
                                              value, first_replay if index == 0 else None))
        module.json_artifact(writer, module.tile_checkpoint_path(ctx, items[-1]['tile'], attempt), checkpoint)
    return receipts
