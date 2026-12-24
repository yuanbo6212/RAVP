"""Figure 2. Count successful modes under different observation partitions.

Only the column groups change. A row must be chosen once for every group.
This worked example uses the completion matrix printed in the paper.
"""
from itertools import combinations

MODES = frozenset(range(6))
# Entry j lists the modes that complete when the controller commits to row j.
ROWS = ({2}, {0, 1}, {0, 1}, {2}, {2, 3}, set(), {4, 5})
HISTORIES = {
    "Fixed choice": (MODES,),
    "Full through 6.7 s": ({0, 2, 4}, {1, 3, 5}),
    "Target through 6.8 s": ({0, 1}, {2, 3}, {4}, {5}),
    "Full through 6.8 s": tuple({m} for m in sorted(MODES)),
}


def best_count(groups, rows=ROWS):
    """Maximize the equally weighted number of completed modes, group by group."""
    if not groups or not all(groups) or set().union(*groups) != MODES:
        raise ValueError("The groups must cover all six modes.")
    if sum(map(len, groups)) != len(MODES):
        raise ValueError("A mode may occur in only one group.")
    return sum(max(len(row & group) for row in rows) for group in groups)


def smallest_library(groups):
    """Find the fewest distinct rows needed to cover every group in full."""
    for n in range(1, len(ROWS) + 1):
        for indices in combinations(range(len(ROWS)), n):
            if best_count(groups, [ROWS[j] for j in indices]) == len(MODES):
                return indices
    return None


def main():
    fixed = best_count(HISTORIES["Fixed choice"])
    print(f"{'Observations':<24}  Groups  Covered  Gain (pp)")
    for name, groups in HISTORIES.items():
        hits = best_count(groups)
        gain = 100 * (hits - fixed) / len(MODES)
        print(f"{name:<24}  {len(groups):6}  {hits:5}/6  {gain:9.2f}")
    print("Smallest full library for target observations at 6.8 s:",
          smallest_library(HISTORIES["Target through 6.8 s"]))


if __name__ == "__main__":
    main()
