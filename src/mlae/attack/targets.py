"""Validated target generation shared by score, decision and white-box tasks."""
from dataclasses import dataclass, field
import random
import numpy as np
from .types import AttackSample

def binary_labels(y):
    value = np.asarray(y)
    if value.ndim not in (1, 2) or not np.isin(value, [-1, 0, 1]).all():
        raise ValueError('labels must be a vector/matrix containing -1, 0 or 1')
    return (value > 0).astype(np.int64)

@dataclass
class TargetSpec:
    mode: str = 'random'
    hide_count: int = 0
    add_count: int = 0
    flip_count: int = 0
    hide_labels: list = field(default_factory=list)
    add_labels: list = field(default_factory=list)
    preserve_others: bool = True
    seed: int = 1234

    @classmethod
    def from_config(cls, config=None):
        if isinstance(config, cls): return config
        if config is None: return cls()
        cfg = dict(config)
        attack_type = cfg.pop('attack_type', None)
        if attack_type is not None:
            attack_type = str(attack_type).lower()
            if attack_type not in {'targeted', 'untargeted'}:
                raise ValueError("attack_type must be 'targeted' or 'untargeted'")
            configured_mode = cfg.get('mode')
            if attack_type == 'untargeted':
                if configured_mode not in (None, 'untargeted'):
                    raise ValueError("untargeted attack_type cannot use a targeted mode")
                if int(cfg.get('hide_count', 0)) or int(cfg.get('add_count', 0)):
                    raise ValueError('untargeted attacks do not use hide_count/add_count')
                cfg['mode'] = 'untargeted'
            elif configured_mode == 'untargeted':
                raise ValueError("targeted attack_type cannot use mode='untargeted'")
            else:
                cfg.setdefault('mode', 'random')
        # An explicit hide/add count makes the random target rule configurable.
        if cfg.get('mode', 'random') == 'random' and (
                'hide_count' in cfg or 'add_count' in cfg):
            cfg['mode'] = 'random_counts'
        spec = cls(**cfg)
        if spec.mode not in {'random','random_counts','hide_single','add_single','hide_all',
                             'add_all','flip_all','flip_k','specific','untargeted'}:
            raise ValueError('unsupported target mode: '+spec.mode)
        for name in ('hide_count','add_count','flip_count'):
            val = getattr(spec, name)
            if isinstance(val, bool) or not isinstance(val, int) or val < 0:
                raise ValueError(name+' must be a nonnegative integer')
        if spec.mode == 'flip_k' and spec.flip_count < 1:
            raise ValueError('flip_k requires k >= 1')
        if spec.mode == 'random_counts' and spec.hide_count+spec.add_count == 0:
            raise ValueError('at least one label must change')
        return spec

    def generate(self, y, rng=None):
        original = binary_labels(y)
        one = original.ndim == 1
        rows = np.atleast_2d(original)
        out = rows.copy(); selected = np.zeros_like(rows, dtype=bool)
        rng = rng or random.Random(self.seed)
        for row_index, row in enumerate(rows):
            pos = np.flatnonzero(row).tolist(); neg = np.flatnonzero(1-row).tolist()
            hide, add = [], []
            if self.mode == 'untargeted':
                selected[row_index] = True
                continue
            if self.mode == 'random': h, a = 1, 1
            elif self.mode == 'hide_single': h, a = 1, 0
            elif self.mode == 'add_single': h, a = 0, 1
            elif self.mode == 'random_counts': h, a = self.hide_count, self.add_count
            else: h, a = 0, 0
            if h > len(pos) or a > len(neg):
                raise ValueError(f'infeasible target at row {row_index}: need {h} positive/{a} negative labels')
            hide, add = rng.sample(pos,h), rng.sample(neg,a)
            if self.mode == 'hide_all': hide = pos
            elif self.mode == 'add_all': add = neg
            elif self.mode == 'flip_all': hide, add = pos, neg
            elif self.mode == 'flip_k':
                if self.flip_count > len(row): raise ValueError('k exceeds class count')
                ids = rng.sample(list(range(len(row))), self.flip_count)
                hide = [i for i in ids if row[i]]; add = [i for i in ids if not row[i]]
            elif self.mode == 'specific':
                hide, add = list(self.hide_labels), list(self.add_labels)
                ids = hide+add
                if any(isinstance(i,bool) or not isinstance(i,(int,np.integer)) or i<0 or i>=len(row) for i in ids):
                    raise ValueError('label indices must be integers in [0, class_count)')
                if len(set(ids)) != len(ids): raise ValueError('duplicate or overlapping label indices')
                if any(not row[i] for i in hide) or any(row[i] for i in add):
                    raise ValueError('hide labels must be positive and add labels negative')
            out[row_index,hide] = 0; out[row_index,add] = 1
            selected[row_index,hide+add] = True
            if not selected[row_index].any(): raise ValueError('target changes no labels')
        mask = np.ones_like(selected) if self.preserve_others else selected
        return (out[0],mask[0]) if one else (out,mask)

    def is_feasible(self,y):
        try: self.generate(y); return True
        except ValueError: return False


def make_sample(raw_sample, target_spec=None):
    data = dict(raw_sample)
    original = binary_labels(data["original_labels"])
    if target_spec is not None or "target_labels" not in data:
        policy = TargetSpec.from_config(target_spec)
        target, mask = policy.generate(original)
    else:
        target = binary_labels(data["target_labels"])
        mask = data.get("target_mask", np.ones_like(target, dtype=bool))
    return AttackSample(str(data["sample_id"]), data["image"], original, target, mask,
                        data.get("ranking_pairs"), data.get("metadata", {}))
