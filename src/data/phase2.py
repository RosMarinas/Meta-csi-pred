from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np


@dataclass
class EventRegime:
    """Describes one event regime family for semi-synthetic episode generation.

    Attributes:
        regime_id: A unique identifier for the regime family (e.g.
            "fast_drop_fast_recovery", "fast_drop_slow_recovery").
        params: Latent regime parameters that control event shape, duration,
            magnitude, etc. The exact key set is regime-family specific.
    """

    regime_id: str
    params: dict[str, float] = field(default_factory=dict)


@dataclass
class SemiSyntheticEpisode:
    """A single episode (task) built on a real CSI background trace.

    Attributes:
        background_source: Identity of the background trace's motion source,
            one of "sub_Fan", "sub_Human", "sub_IRobot", "sub_Pet".
        regime: The event regime injected into this episode.
        support_indices: Frame indices (into the background trace) used as
            the MAML support set.
        query_indices: Frame indices (into the background trace) used as
            the MAML query set.
        target: Target values for each window, shape ``(num_windows, 1)``. The
            semantics depend on ``target_type``.  ``None`` when targets have
            not yet been generated.
        target_type: One of "future_max_drop" | "threshold_crossing".
        metadata: Free-form metadata dict for additional episode attributes.
    """

    background_source: str
    regime: EventRegime
    support_indices: np.ndarray
    query_indices: np.ndarray
    target: np.ndarray | None = None
    target_type: str = "future_max_drop"
    metadata: dict[str, Any] = field(default_factory=dict)
