"""Support control logic for Phase 2A screening.

Defines how to construct support/query splits with different information
controls: correct (same regime), mismatched (different regime), weak
(time-adjacent but non-informative).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from src.data.traces import CsiTrace


@dataclass
class EpisodeData:
    """Per-episode data for screening.

    Stores per-frame features and target values for one Phase 2A episode,
    along with the original support/query split and regime label.

    Attributes:
        regime_id: Regime family identifier.
        features: Per-frame CSI features, shape ``(T, D)``.
        targets: Target values aligned with ``indices``, shape ``(N,)``.
        indices: Frame indices (into ``features``) for which targets exist,
            shape ``(N,)``.  Normally ``support_indices + query_indices``.
        support_mask: Boolean mask of length ``N``, True for support frames.
        query_mask: Boolean mask of length ``N``, True for query frames.
        onset_frame: Frame index (into ``features``) of the event onset.
        metadata: Original trace metadata.
    """

    regime_id: str
    features: np.ndarray
    targets: np.ndarray
    indices: np.ndarray
    support_mask: np.ndarray
    query_mask: np.ndarray
    onset_frame: int
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.features = np.asarray(self.features)
        self.targets = np.asarray(self.targets)
        self.indices = np.asarray(self.indices)
        self.support_mask = np.asarray(self.support_mask)
        self.query_mask = np.asarray(self.query_mask)


def episode_split(episode: EpisodeData) -> str | None:
    meta = episode.metadata.get("phase2a", {})
    split = meta.get("split")
    return None if split is None else str(split)


def filter_episodes_by_split(
    episodes: list[EpisodeData],
    split: str | None,
) -> list[EpisodeData]:
    if split is None:
        return list(episodes)
    return [episode for episode in episodes if episode_split(episode) == split]


def extract_episodes_from_traces(
    traces: list[CsiTrace],
) -> list[EpisodeData]:
    """Convert Phase 2A CsiTrace objects to EpisodeData for screening.

    Each trace is expected to carry ``trace.metadata["phase2a"]`` with keys
    ``regime_id``, ``target``, ``support_indices``, ``query_indices``, and
    ``onset_frame``.

    Args:
        traces: Phase 2A episode traces from :func:`prepare_phase2a`.

    Returns:
        List of :class:`EpisodeData` objects, one per trace.
    """
    episodes: list[EpisodeData] = []
    for trace in traces:
        meta = trace.metadata.get("phase2a", {})
        if not meta:
            continue

        regime_id = str(meta["regime_id"])
        targets = np.asarray(meta["target"], dtype=np.float64).ravel()
        support_idx = np.asarray(meta["support_indices"], dtype=int).ravel()
        query_idx = np.asarray(meta["query_indices"], dtype=int).ravel()

        indices = np.concatenate([support_idx, query_idx])
        support_mask = np.zeros(len(indices), dtype=bool)
        support_mask[: len(support_idx)] = True
        query_mask = np.zeros(len(indices), dtype=bool)
        query_mask[len(support_idx) :] = True

        onset_frame = int(meta.get("onset_frame", 0))

        episode = EpisodeData(
            regime_id=regime_id,
            features=np.asarray(trace.csi_amplitude, dtype=np.float64),
            targets=targets,
            indices=indices,
            support_mask=support_mask,
            query_mask=query_mask,
            onset_frame=onset_frame,
            metadata=dict(trace.metadata),
        )
        episodes.append(episode)

    return episodes


def _frame_index_to_target(
    episode: EpisodeData,
) -> dict[int, float]:
    """Build mapping from frame index to target value."""
    mapping: dict[int, float] = {}
    for idx, frame_i in enumerate(episode.indices):
        mapping[int(frame_i)] = float(episode.targets[idx])
    return mapping


def _select_frames_from_episode(
    episode: EpisodeData,
    count: int,
    prefer_indices: np.ndarray,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    """Select ``count`` frames from ``episode``, preferring those in ``prefer_indices``.

    If ``prefer_indices`` has fewer than ``count`` elements, remaining slots
    are filled from the episode's other available indices (where targets exist).

    Returns ``(frame_indices, target_values)``, each of length ``count``.
    """
    target_map = _frame_index_to_target(episode)
    all_available = np.array(list(target_map.keys()), dtype=int)

    preferred = np.array([i for i in prefer_indices if i in target_map], dtype=int)
    rng.shuffle(preferred)

    if len(preferred) >= count:
        chosen = preferred[:count]
    else:
        remaining = np.array(
            [i for i in all_available if i not in set(preferred)], dtype=int
        )
        rng.shuffle(remaining)
        needed = count - len(preferred)
        chosen = np.concatenate([preferred, remaining[:needed]])

    targets_chosen = np.array([target_map[int(i)] for i in chosen], dtype=np.float64)
    return chosen, targets_chosen


def _window_features(
    features: np.ndarray,
    frame_indices: np.ndarray,
    history_window: int,
) -> np.ndarray:
    """Form windowed feature matrices for given frame indices.

    For each frame index ``i``, extracts ``features[i - history_window + 1 : i + 1]``
    as a window.  Windows that extend before index 0 are zero-padded at the front.

    Args:
        features: Per-frame features, shape ``(T, D)``.
        frame_indices: Target frame indices, shape ``(N,)``.
        history_window: Number of frames in each history window.

    Returns:
        Windowed features, shape ``(N, history_window, D)``.
    """
    T, D = features.shape
    windows = np.zeros((len(frame_indices), history_window, D), dtype=features.dtype)

    for row, idx in enumerate(frame_indices):
        start = max(0, int(idx) - history_window + 1)
        end = int(idx) + 1
        segment = features[start:end]
        if len(segment) > history_window:
            segment = segment[-history_window:]
        if len(segment) <= history_window:
            windows[row, -len(segment) :] = segment
        else:
            windows[row] = segment[-history_window:]

    return windows


def build_support_query_sets(
    episodes: list[EpisodeData],
    target_episode_idx: int,
    support_size: int,
    query_size: int,
    control: str = "correct",
    history_window: int = 10,
    rng: np.random.Generator | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build support/query sets for a target episode under a given control.

    Args:
        episodes: All available episodes.
        target_episode_idx: Index into ``episodes`` for the target (query comes
            from this episode).
        support_size: Number of support frames to select.
        query_size: Number of query frames to select.
        control: One of ``"correct"``, ``"mismatched"``, ``"weak"``.
        history_window: Number of history frames per windowed sample.
        rng: Seeded random generator.

    Returns:
        ``(support_X, support_y, query_X, query_y)`` where each ``X`` has shape
        ``(batch, history_window, D)`` and each ``y`` has shape ``(batch,)``.

    Raises:
        ValueError: On unknown control type or missing regime groups.
    """
    if rng is None:
        rng = np.random.default_rng(42)

    target = episodes[target_episode_idx]

    # ---- Select support frames ----
    if control == "correct":
        same_regime = [
            ep
            for i, ep in enumerate(episodes)
            if ep.regime_id == target.regime_id and i != target_episode_idx
        ]
        if not same_regime:
            # Fall back to target's own support frames if no other same-regime
            # episode exists
            source_ep = target
            prefer_idx = target.indices[target.support_mask]
        else:
            source_ep = same_regime[rng.integers(len(same_regime))]
            prefer_idx = source_ep.indices[source_ep.support_mask]

    elif control == "mismatched":
        diff_regime = [
            ep
            for ep in episodes
            if ep.regime_id != target.regime_id
        ]
        if not diff_regime:
            raise ValueError(
                f"no mismatched-regime episodes found for regime {target.regime_id}"
            )
        source_ep = diff_regime[rng.integers(len(diff_regime))]
        prefer_idx = source_ep.indices[source_ep.support_mask]

    elif control == "weak":
        # Use the target episode's own pre-onset frames as weak support
        source_ep = target
        # Pre-onset frames are those before onset_frame that still have targets
        all_idx = target.indices
        target_map = _frame_index_to_target(target)
        pre_onset = np.array(
            [i for i in all_idx if int(i) < target.onset_frame and int(i) in target_map],
            dtype=int,
        )
        if len(pre_onset) == 0:
            # Fall back to earliest available frames
            sorted_idx = np.sort(all_idx)
            pre_onset = sorted_idx[: min(support_size * 2, len(sorted_idx))]
        prefer_idx = pre_onset

    else:
        raise ValueError(f"unknown support control: {control!r}")

    support_frames, support_targets = _select_frames_from_episode(
        source_ep, support_size, prefer_idx, rng,
    )

    # ---- Select query frames (always from target episode) ----
    query_prefer = target.indices[target.query_mask]
    query_frames, query_targets = _select_frames_from_episode(
        target, query_size, query_prefer, rng,
    )

    # ---- Form windowed features ----
    support_X = _window_features(source_ep.features, support_frames, history_window)
    query_X = _window_features(target.features, query_frames, history_window)

    return support_X, support_targets, query_X, query_targets


def group_episodes_by_regime(
    episodes: list[EpisodeData],
) -> dict[str, list[EpisodeData]]:
    """Group episodes by regime_id."""
    groups: dict[str, list[EpisodeData]] = {}
    for ep in episodes:
        groups.setdefault(ep.regime_id, []).append(ep)
    return groups
