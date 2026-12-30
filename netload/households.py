"""Step 2: drop the flagged meters and draw the households once, with a fixed seed."""
import numpy as np
import pandas as pd

from netload.config import (DEMO_NAMES, FLAGGED_LIST, GROUPS, HOUSEHOLD_LIST,
                            PER_TYPE, PROCESSED, SEED)


def draw(screening, seed=SEED):
    """Draw 27 unflagged meters per type: 20 federation, 5 new, 2 development."""
    rng = np.random.default_rng(seed)
    roles = [role for role, count in PER_TYPE.items() for _ in range(count)]
    parts = []
    for group in GROUPS:
        pool = screening[(screening.group == group) & ~screening.flagged].meter
        meters = rng.choice(np.sort(pool), size=len(roles), replace=False)
        parts.append(pd.DataFrame({"meter": meters, "group": group, "role": roles}))
    return pd.concat(parts, ignore_index=True)


def mark_demo(households):
    """Give the first federation household of seven types a demo device."""
    first = households[households.role == "federation"].groupby("group", sort=False).head(1)
    households["demo"] = ""
    households.loc[first.index[: len(DEMO_NAMES)], "demo"] = DEMO_NAMES
    return households


def main():
    """Write data/flagged_meters.csv and data/households.csv; both are committed."""
    screening = pd.read_csv(PROCESSED / "screening.csv")
    screening[screening.flagged].drop(columns="flagged").to_csv(FLAGGED_LIST, index=False)
    households = mark_demo(draw(screening))
    households.to_csv(HOUSEHOLD_LIST, index=False)
    print(households.groupby("role").size().to_string())


if __name__ == "__main__":
    main()
