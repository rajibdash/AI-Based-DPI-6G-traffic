# Author: Rajib Dash
"""Online path: flows in, verdicts and network actions out."""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from dataclasses import asdict, dataclass
from itertools import islice

from .data.flow import Flow
from .data.synthetic import BENIGN_CLASSES, CLASSES
from .explain import explain_flow
from .features.extraction import build_dataset
from .models.networks import FlowClassifier
from .sdn.controller import OnosController
from .training.trainer import class_probabilities


@dataclass
class Verdict:
    src: str
    dst: str
    sport: int
    dport: int
    proto: int
    predicted: str      # most likely class on the chosen side
    score: float        # total probability of the attack classes
    action: str         # allow | rate_limit | drop
    reasons: list[tuple[str, float]]

    to_dict = asdict


class InspectionEngine:
    """Below ``threshold``: allow. Above it: rate-limit. Above ``drop_at``: drop."""

    def __init__(self, model: FlowClassifier, threshold: float, drop_at: float = 0.95,
                 controller: OnosController | None = None, explain: bool = True):
        self.model, self.threshold = model, threshold
        self.drop_at = max(drop_at, threshold)
        self.controller, self.explain = controller, explain

    def run(self, flows: Iterable[Flow], batch: int = 256) -> Iterator[Verdict]:
        it = iter(flows)
        while chunk := list(islice(it, batch)):
            yield from self.inspect(chunk)

    def inspect(self, flows: list[Flow]) -> list[Verdict]:
        data = build_dataset(flows)
        probs = class_probabilities(self.model, data)
        k = len(BENIGN_CLASSES)
        verdicts = []
        for i, flow in enumerate(flows):
            score = float(probs[i, k:].sum())
            alert = score > self.threshold
            action = "allow" if not alert else "drop" if score >= self.drop_at else "rate_limit"
            # Name an attack class for alerts even when a benign class is the single likeliest.
            best = k + probs[i, k:].argmax() if alert else probs[i, :k].argmax()
            reasons = explain_flow(self.model, data.seq[i], data.stats[i]) if alert and self.explain else []
            verdicts.append(Verdict(*flow.key, CLASSES[int(best)], score, action, reasons))
            if self.controller:
                self.controller.enforce(flow.key, action)
        return verdicts
