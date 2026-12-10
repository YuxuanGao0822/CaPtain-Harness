"""Unit tests for host-only mark state snapshots and post-calibration state restoration."""
from __future__ import annotations

import numpy as np

from captain_harness.adapters.libero.backend import LiberoActionBackend
from captain_harness.server.env_server import EpisodeServerState, build_parser


def test_build_parser_has_frontier_snapshot_and_restore_flags() -> None:
    parser = build_parser()
    args = parser.parse_args([
        "--suite", "libero_10",
        "--task-id", "3",
        "--output-dir", "/tmp/ep",
        "--save-mark-states",
        "--post-calibration-state-file", "/tmp/state.npy",
        "--post-calibration-state-sha256", "abc123",
    ])
    assert args.save_mark_states is True
    assert str(args.post_calibration_state_file) == "/tmp/state.npy"
    assert args.post_calibration_state_sha256 == "abc123"


def test_sync_external_state_updates_observation_gripper_and_refreshes_lazy_cache() -> None:
    backend = object.__new__(LiberoActionBackend)
    backend._observation = {"robot0_gripper_qpos": np.array([0.04, -0.04])}
    backend._gripper_open_fraction = 1.0
    backend._gripper_command_fraction = 1.0

    class _FakeLazy:
        def __init__(self) -> None:
            self.snap = "stale_snapshot"
            self.events: list[str] = []

        def _snapshot(self) -> None:
            assert self.snap is None
            self.snap = "fresh_snapshot"
            self.events.append("snapshot")

        def materialize(self, obs: dict) -> dict:
            assert self.snap == "fresh_snapshot"
            obs["agentview_image"] = np.ones((4, 4, 3), dtype=np.uint8)
            self.snap = None
            self.events.append("materialize")
            return obs

    lazy = _FakeLazy()
    backend._lazy_cameras = lazy

    restored = {"robot0_gripper_qpos": np.array([0.01, -0.01]), "agentview_image": np.zeros((4, 4, 3), dtype=np.uint8)}
    backend.sync_external_state(restored)

    assert backend._observation is restored
    assert np.isclose(backend._gripper_open_fraction, 0.25)
    assert np.isclose(backend._gripper_command_fraction, 0.25)
    assert lazy.snap is None
    assert lazy.events == ["snapshot", "materialize"]
    assert int(restored["agentview_image"].sum()) == 4 * 4 * 3


def test_server_arg_equals_forwarding_parses_into_env_server_parser() -> None:
    import argparse

    outer = argparse.ArgumentParser()
    outer.add_argument("--server-arg", action="append", default=[])
    outer_args = outer.parse_args([
        "--server-arg=--save-mark-states",
        "--server-arg=--post-calibration-state-file",
        "--server-arg=/tmp/fork_state.npy",
        "--server-arg=--post-calibration-state-sha256",
        "--server-arg=deadbeef",
    ])
    inner_args = build_parser().parse_args([
        "--suite", "libero_10",
        "--task-id", "2",
        "--output-dir", "/tmp/ep",
        *outer_args.server_arg,
    ])
    assert inner_args.save_mark_states is True
    assert str(inner_args.post_calibration_state_file) == "/tmp/fork_state.npy"
    assert inner_args.post_calibration_state_sha256 == "deadbeef"


def test_mark_saves_flattened_sim_state_only_when_flag_enabled(tmp_path) -> None:
    expected = np.array([0.1, 0.2, -0.3, 1.5], dtype=np.float64)

    class _FakeEnv:
        def get_sim_state(self):
            return expected

    class _FakeAudit:
        def header(self):
            return {"goals": []}

        def sample(self):
            return {"schema_version": "hidden-object-audit/v2", "eef": [0.0, 0.0, 0.5], "objects": {}, "goal_states": {}}

    for enabled in (False, True):
        out_dir = tmp_path / f"ep_{enabled}"
        args = build_parser().parse_args([
            "--suite", "libero_goal",
            "--task-id", "0",
            "--output-dir", str(out_dir),
            *(["--save-mark-states"] if enabled else []),
        ])
        state = EpisodeServerState(args)
        state.env = _FakeEnv()
        state._hidden_object_audit = _FakeAudit()
        try:
            reply = state._mark_impl(3)
            assert reply == {"ok": True}
            npy_path = out_dir / "mark_states" / "req_3.npy"
            if enabled:
                assert npy_path.is_file()
                loaded = np.load(npy_path, allow_pickle=False)
                assert np.array_equal(loaded, expected)
            else:
                assert not npy_path.exists()
        finally:
            state.worker.shutdown(wait=False)
