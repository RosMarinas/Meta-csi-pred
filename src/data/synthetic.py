from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np

from src.data.traces import CsiTrace


def _apply_trend_shift(
    csi: np.ndarray,
    start_frame: int,
    duration: int,
    magnitude: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """Apply a gradual amplitude ramp (trend change) starting at start_frame."""
    T, S = csi.shape
    ramp = np.zeros(T)
    end = min(start_frame + duration, T)
    ramp[start_frame:end] = magnitude * np.linspace(0.0, 1.0, end - start_frame)
    ramp[end:] = magnitude
    subcarrier_weights = 1.0 + 0.3 * np.sin(np.linspace(0, np.pi, S))
    return csi + ramp[:, None] * subcarrier_weights[None, :]


def _apply_occlusion_fade(
    csi: np.ndarray,
    start_frame: int,
    duration: int,
    magnitude: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """Apply a multiplicative fade (occlusion) starting at start_frame."""
    T, S = csi.shape
    fade = np.ones(T)
    end = min(start_frame + duration, T)
    fade[start_frame:end] = 1.0 - magnitude * np.linspace(0.0, 1.0, end - start_frame) * 0.5
    fade[end:] = 1.0 - magnitude * 0.5
    return csi * np.clip(fade[:, None], 0.3, 1.0)


_EVENT_FUNCTIONS: dict[str, Any] = {
    "trend_shift": _apply_trend_shift,
    "occlusion": _apply_occlusion_fade,
}


def generate_synthetic_trace(
    environment_id: str,
    segment_id: str,
    length: int,
    num_subcarriers: int,
    seed: int,
    source: str = "synthetic",
    noise_std: float = 0.03,
    temporal_amplitude: float = 0.25,
    event_type: str | None = None,
    event_start_frame: int | None = None,
    event_duration: int = 10,
    event_magnitude: float = 0.3,
    synthetic_profile: str | None = None,
) -> CsiTrace:
    if length <= 0:
        raise ValueError("length must be positive")
    if num_subcarriers <= 0:
        raise ValueError("num_subcarriers must be positive")
    if event_type is not None and event_type not in _EVENT_FUNCTIONS:
        raise ValueError(f"unknown event_type: {event_type!r}; supported: {list(_EVENT_FUNCTIONS)}")
    if event_type is not None and event_start_frame is None:
        raise ValueError("event_start_frame is required when event_type is set")
    if event_type is None and event_start_frame is not None:
        raise ValueError("event_start_frame requires event_type to be set")
    if event_start_frame is not None and not (0 <= event_start_frame < length):
        raise ValueError(f"event_start_frame must be in [0, {length}), got {event_start_frame}")

    env_index = _environment_index(environment_id)
    rng = np.random.default_rng(seed)
    timestamps = np.arange(length, dtype=float)
    subcarrier_axis = np.linspace(0.0, 2.0 * np.pi, num_subcarriers, endpoint=False)
    time_axis = np.arange(length, dtype=float)

    base_pattern = (env_index + 1) * 0.35 + np.sin(subcarrier_axis + env_index * 0.7)
    temporal_frequency = 0.035 + env_index * 0.012
    temporal_phase = env_index * 0.6
    temporal_component = temporal_amplitude * np.sin(2.0 * np.pi * temporal_frequency * time_axis + temporal_phase)
    drift = (env_index + 1) * 0.002 * time_axis
    noise = rng.normal(loc=0.0, scale=noise_std, size=(length, num_subcarriers))
    csi_amplitude = base_pattern[None, :] + temporal_component[:, None] + drift[:, None] + noise

    if event_type is not None:
        csi_amplitude = _EVENT_FUNCTIONS[event_type](
            csi_amplitude, event_start_frame, event_duration, event_magnitude, rng,
        )

    trace = CsiTrace(
        source=source,
        environment_id=environment_id,
        session_id=f"{source}-{environment_id}",
        segment_id=str(segment_id),
        timestamps=timestamps,
        csi_amplitude=csi_amplitude,
        metadata={
            "synthetic": {
                "environment_id": environment_id,
                "segment_id": str(segment_id),
                "length": length,
                "num_subcarriers": num_subcarriers,
                "seed": seed,
                "noise_std": noise_std,
                "temporal_amplitude": temporal_amplitude,
                "environment_index": env_index,
                "temporal_frequency": temporal_frequency,
            }
        },
    )
    if event_type is not None:
        trace.metadata["synthetic"]["event_type"] = event_type
        trace.metadata["synthetic"]["event_start_frame"] = event_start_frame
        trace.metadata["synthetic"]["event_duration"] = event_duration
        trace.metadata["synthetic"]["event_magnitude"] = event_magnitude
    if synthetic_profile is not None:
        trace.metadata["synthetic"]["synthetic_profile"] = synthetic_profile
    return trace.validate()


def generate_synthetic_traces(
    environments: Sequence[str] = ("A", "B", "C"),
    segments_per_env: int = 2,
    length: int = 128,
    num_subcarriers: int = 32,
    seed: int = 0,
    source: str = "synthetic",
    noise_std: float = 0.03,
    temporal_amplitude: float = 0.25,
    synthetic_profile: str | None = None,
) -> list[CsiTrace]:
    if segments_per_env <= 0:
        raise ValueError("segments_per_env must be positive")
    if synthetic_profile not in {None, "toy_maml_events"}:
        raise ValueError("synthetic_profile must be None or 'toy_maml_events'")

    traces: list[CsiTrace] = []
    for env_offset, environment_id in enumerate(environments):
        for segment_index in range(segments_per_env):
            segment_seed = seed + env_offset * 10_000 + segment_index
            event_kwargs: dict[str, Any] = {}
            if synthetic_profile == "toy_maml_events":
                event_kwargs = _toy_maml_event_kwargs(
                    env_offset=env_offset,
                    segment_index=segment_index,
                    length=length,
                    seed=segment_seed,
                )
            traces.append(
                generate_synthetic_trace(
                    environment_id=environment_id,
                    segment_id=f"segment-{segment_index}",
                    length=length,
                    num_subcarriers=num_subcarriers,
                    seed=segment_seed,
                    source=source,
                    noise_std=noise_std,
                    temporal_amplitude=temporal_amplitude,
                    synthetic_profile=synthetic_profile,
                    **event_kwargs,
                )
            )
    return traces


def _toy_maml_event_kwargs(env_offset: int, segment_index: int, length: int, seed: int) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    start_low = max(1, length // 10)
    start_high = max(start_low + 1, length // 3 + 1)
    max_duration = max(4, length // 4)
    event_type = "trend_shift" if (env_offset + segment_index) % 2 == 0 else "occlusion"
    return {
        "event_type": event_type,
        "event_start_frame": int(rng.integers(start_low, start_high)),
        "event_duration": min(length - start_low, max(4, length // 8 + (segment_index % 3) * 2)),
        "event_magnitude": round(0.25 + env_offset * 0.08 + segment_index * 0.03, 3),
    }


def _environment_index(environment_id: Any) -> int:
    text = str(environment_id)
    if len(text) == 1 and text.isalpha():
        return ord(text.upper()) - ord("A")
    return sum((index + 1) * ord(char) for index, char in enumerate(text)) % 997
