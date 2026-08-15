"""Cross-language parity check for the C++ Nexto obs builder.

The C++ eval binary dumps, for a set of in-game states, the RAW arena state
(car pos/quat/vel/angvel/boost/flags, ball state, boost pad timers, previous
controls) together with the (q, kv, m) tensors its own NextoObs built and the
action index it chose. This script rebuilds the SAME obs with the vendored
Python builder (botlib.nexto), runs the same TorchScript model, and reports:

  * max |diff| on q, kv, m
  * how many argmax action indices agree

Usage:
    build-eval/BotTrain --eval-match <ckpt> nexto --games 8 \\
        --nexto-parity-out /tmp/nexto_parity.json
    python tools/nexto_parity.py /tmp/nexto_parity.json
"""
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from botlib.nexto.adapter import _MODEL_PATH, _N_PADS, NextoPolicy  # noqa: E402
from botlib.nexto.nexto_obs import (  # noqa: E402
    BALL_STATE_LENGTH, PLAYER_INFO_LENGTH, NextoObsBuilder,
)


def encode_case(case: dict) -> np.ndarray:
    """Same layout as adapter._encode_v2_state, but from the C++ JSON dump.

    NOTE: the inverted ball / inverted car blocks are zeros here exactly as in
    the adapter -- batched_build_obs never reads them.
    """
    row = [0.0, 0.0, 0.0]
    row += [float(t == 0.0) for t in case["pad_timers"]]
    assert len(case["pad_timers"]) == _N_PADS
    ball = case["ball"]
    for _ in range(2):  # ball, then the (unused) inverted ball
        row += list(ball["pos"]) + list(ball["vel"]) + list(ball["ang_vel"])
    for p in case["players"]:
        row += [0.0, float(p["team"])]
        row += list(p["pos"])
        row += list(p["quat"])          # (w, x, y, z), same convention as rlgym v1
        row += list(p["vel"])
        row += list(p["ang_vel"])
        row += [0.0] * 13               # inverted car data (unused)
        row += [0.0] * 5                # match stats (unused)
        row += [
            float(p["is_demoed"]),
            float(p["on_ground"]),
            0.0,                        # ball_touched (unused)
            float(p["has_flip"]),
            float(p["boost"]) / 100.0,
        ]
    encoded = np.asarray(row, dtype=np.float64)[None, :]
    expected = 3 + _N_PADS + 2 * (BALL_STATE_LENGTH // 2) + len(case["players"]) * PLAYER_INFO_LENGTH
    assert encoded.shape[1] == expected, (encoded.shape, expected)
    return encoded


def main() -> None:
    path = sys.argv[1] if len(sys.argv) > 1 else "/tmp/nexto_parity.json"
    cases = json.load(open(path))["cases"]
    assert cases, f"no cases in {path}"

    builder = NextoObsBuilder()
    actor = torch.jit.load(open(_MODEL_PATH, "rb"))
    actor.eval()
    torch.set_num_threads(1)
    action_map = NextoPolicy._build_action_map()

    worst = {"q": 0.0, "kv": 0.0, "m": 0.0}
    worst_case = {"q": -1, "kv": -1, "m": -1}
    action_agree = 0
    logit_gaps = []

    for ci, case in enumerate(cases):
        n_players = len(case["players"])
        i = case["self_index"]
        all_obs = builder.batched_build_obs(encode_case(case))
        prev = np.asarray(case["players"][i]["prev_action"], dtype=np.float64)
        builder.add_actions(all_obs, prev, i)
        q_py, kv_py, m_py = (np.asarray(x, dtype=np.float64) for x in all_obs[i])
        # Python shapes: q (1, 1, 32), kv (1, n_ent, 24), m (1, n_ent)
        q_py, kv_py, m_py = q_py.reshape(-1), kv_py.reshape(-1), m_py.reshape(-1)

        n_ent = n_players + 1 + _N_PADS
        q_cpp = np.asarray(case["q"], dtype=np.float64)
        kv_cpp = np.asarray(case["kv"], dtype=np.float64)
        m_cpp = np.asarray(case["m"], dtype=np.float64)
        assert q_cpp.size == 32 and kv_cpp.size == n_ent * 24 and m_cpp.size == n_ent

        for name, a, b in (("q", q_py, q_cpp), ("kv", kv_py, kv_cpp), ("m", m_py, m_cpp)):
            d = float(np.abs(a - b).max())
            if d > worst[name]:
                worst[name], worst_case[name] = d, ci

        # Action parity: run the Python model on the PYTHON obs and compare the
        # mapped argmax against what C++ picked (C++ ran the same model on its obs).
        state = tuple(torch.from_numpy(np.asarray(s)).float() for s in all_obs[i])
        with torch.no_grad():
            out, _ = actor(state)
        logits = out.squeeze()
        py_idx = int(torch.argmax(logits))
        py_mapped = int(action_map[py_idx])
        cpp_mapped = int(case["mapped_action_index"])
        if py_mapped == cpp_mapped:
            action_agree += 1
        else:
            top2 = torch.topk(logits, 2).values
            gap = float(top2[0] - top2[1])
            logit_gaps.append((ci, py_idx, int(case["nexto_action_index"]), gap))
            print(f"  case {ci}: action mismatch py={py_mapped} cpp={cpp_mapped} "
                  f"(top-2 logit gap {gap:.3e})")

    n = len(cases)
    print(f"cases: {n}")
    for name in ("q", "kv", "m"):
        print(f"  max |diff| {name:>2}: {worst[name]:.3e}  (worst case #{worst_case[name]})")
    print(f"  action argmax agreement: {action_agree}/{n}")
    if logit_gaps:
        print(f"  mismatches (case, py_idx, cpp_idx, logit gap): {logit_gaps}")


if __name__ == "__main__":
    main()
