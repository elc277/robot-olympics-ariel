"""Record the default randomisation draws of the pre-course code.

    uv run python tests/fixtures/capture.py        # writes randomization_draws_seed1.json

Writes ``Randomization(samples=5).draw(np.random.default_rng(1), 50)`` field
by field (floats as Python's ``repr``, so they round-trip exactly) for
``tests/test_compat_guards.py::test_default_draws_match_the_pre_change_fixture``.

The fixture pins the draw stream of the code *before* the course model
(experiments/course_design.md, 4.1: step A is today's code verbatim, the
course draws are appended and only made with a course block), so it must
never be re-captured after a change to ``Randomization.draw``; the script
refuses to overwrite an existing fixture unless ``--force`` is given.
"""

import argparse
import dataclasses
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from hexapod.evolve import Randomization  # noqa: E402

FIXTURE = Path(__file__).resolve().with_name("randomization_draws_seed1.json")
SEED = 1
SAMPLES = 5  # the Randomization setting; it does not affect draw()
COUNT = 50


def capture() -> list[dict]:
    """One dict per draw, every ``Scenario`` field, in field order."""
    draws = Randomization(samples=SAMPLES).draw(np.random.default_rng(SEED), COUNT)
    return [dataclasses.asdict(scenario) for scenario in draws]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--force", action="store_true",
                        help="overwrite an existing fixture (only on the pre-change code)")
    args = parser.parse_args(argv)
    if FIXTURE.exists() and not args.force:
        print(f"error: {FIXTURE} exists and pins the pre-change draws; "
              "pass --force to overwrite it", file=sys.stderr)
        return 2
    rows = capture()
    FIXTURE.write_text("[\n" + ",\n".join(json.dumps(row) for row in rows) + "\n]\n")
    print(f"wrote {len(rows)} draws to {FIXTURE}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
