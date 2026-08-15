"""Dump the Nexto-action-index -> our-lookup-index mapping for the C++ eval binary.

The C++ side (EvalMatch.cpp / LoadNextoPolicy) loads this artifact instead of
reimplementing either lookup table. NextoPolicy._build_action_map() hard-fails if
any Nexto row has no unique counterpart in our TrackedLookupAction table, so a
successful run is itself the equivalence proof.

    python tools/dump_nexto_action_map.py [out.json]
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from botlib.nexto.adapter import NextoPolicy  # noqa: E402

DEFAULT_OUT = "/workspace/cpp/data/nexto_action_map.json"


def main() -> None:
    out_path = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_OUT
    mapping = NextoPolicy._build_action_map()
    assert len(mapping) == 90, len(mapping)
    payload = {
        "map": mapping.tolist(),
        "n": int(len(mapping)),
        "identity": bool((mapping == np.arange(len(mapping))).all()),
        "source": "botlib.nexto.adapter.NextoPolicy._build_action_map",
        "note": "Nexto action index -> RLGC::DefaultAction / LookupTableAction index",
    }
    with open(out_path, "w") as f:
        json.dump(payload, f, indent=1)
    print(f"wrote {out_path}: n={payload['n']} identity={payload['identity']}")


if __name__ == "__main__":
    main()
