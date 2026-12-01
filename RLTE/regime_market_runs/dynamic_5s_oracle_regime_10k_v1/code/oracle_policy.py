
"""The two diagnostic routing rules. Only the current label enters decide()."""
from dataclasses import dataclass, field

MAPPING = {"buy":"F","sell":"A"}


@dataclass
class Oracle:
    confirmations: int
    active: str | None = field(default=None,init=False)
    pending: str | None = field(default=None,init=False)
    count: int = field(default=0,init=False)

    def __post_init__(self):
        if self.confirmations not in (1,2):
            raise ValueError("The registered Oracle confirmation count must be 1 or 2.")

    def decide(self, current_true_regime: str):
        nominee = MAPPING[current_true_regime]
        if self.active is None or (nominee!=self.active and self.confirmations==1):
            self.active = nominee
            self.pending, self.count = None, 0
        elif nominee == self.active:
            self.pending, self.count = None, 0
        else:
            self.count = self.count + 1 if nominee == self.pending else 1
            self.pending = nominee
            if self.count == self.confirmations:
                self.active = nominee
                self.pending, self.count = None, 0
        return dict(selected_expert=self.active,classifier_expert=nominee,
                    pending_expert=self.pending,pending_count=self.count)


class NativeLabels:
    """Consume the label of exactly the observation passed into the archived action loop."""

    def __init__(self,pool,slots):
        self.pool = pool
        self.slots = frozenset(slots)
        self.pending = {}

    def exchange(self,command,entries):
        if self.pending:
            raise RuntimeError("A native Oracle decision was not consumed before the next exchange.")
        rows=self.pool.exchange(command,entries)
        for row in rows:
            slot, frame=row[:2]
            if slot in self.slots and (command=="start" or command=="step" and not row[-1]):
                self.pending[slot]=(frame["observation"],frame["current_true_regime_label"])
        return rows

    def consume(self,slot,observation):
        recorded,label=self.pending.pop(slot)
        if recorded is not observation:
            raise RuntimeError("Mismatched Oracle observation identity.")
        return label
