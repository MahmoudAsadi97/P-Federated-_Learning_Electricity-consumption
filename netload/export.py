"""Step 3: write one file for each of the 216 households."""
import numpy as np
import pandas as pd

from netload import clock
from netload.config import HOUSEHOLD_LIST, PROCESSED
from netload.store import save_household


def main():
    """Copy the selected rows of net_kw.npy into data/processed/households/<meter>.npz."""
    screening = pd.read_csv(PROCESSED / "screening.csv")
    row_of = {meter: row for row, meter in enumerate(screening.meter)}
    net = np.load(PROCESSED / "net_kw.npy", mmap_mode="r")
    day, quarter = clock.day_and_quarter(clock.file_labels())
    folder = PROCESSED / "households"
    folder.mkdir(exist_ok=True)
    for old in folder.glob("*.npz"):          # files of an earlier draw must not stay behind
        old.unlink()
    households = pd.read_csv(HOUSEHOLD_LIST)
    for meter, group in zip(households.meter, households.group):
        save_household(folder / f"{meter}.npz", meter, group, day, quarter, net[row_of[meter]])
    print(f"{len(households)} files in {folder}")


if __name__ == "__main__":
    main()
