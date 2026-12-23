# Data quality and sampling decisions

[Return to project](../README.md) · [Inspect the calculations](../notebooks/01_fluvius_audit.ipynb)

## Verified findings

| Check | Evidence | Decision |
|---|---|---|
| Population | 300 distinct meters per equipment group across eight files | Treat each EAN_ID as one client. |
| Energy | No missing values or negative channel readings. Net export occurs in 12.72% of intervals. | Subtract injection from withdrawal in kWh. Multiply by four for interval-average kW. Preserve negative results. |
| Local time | Each meter has 35,136 rows and 35,132 distinct local labels. | Preserve every observation, including the repeated autumn hour. |
| Equipment | Flags are stable. Monthly injection patterns differ from the legend for 17 meters. | Retain source labels. The readings alone cannot establish installation dates. |

## Proposed rules before sampling

Use January through September for screening. Flag seven consecutive days with both channels zero or an inconsistency between expected and observed equipment or injection. The reference run flagged 16 inactivity cases and eight injection cases. A zero run cannot establish vacancy. Review these cases before freezing a sampling policy.

There are at least 292 unflagged candidates per group. The planned split uses 20 federation clients and five unseen clients per group. Freeze the selection seed and verify that the two sets are disjoint. Reserve 15 November through 31 December for testing.

For the seven-day history and next-day target, require eight consecutive 96-interval local days. Excluding windows touching 31 March or 27 October leaves 343 calendar targets per complete meter, including all 47 test dates. This choice leaves performance on affected windows unmeasured.

## Open question

Seven days of history permit a prediction but provide no complete labelled training example for this input length. Define the one-week reference case before running the unseen-household experiment.

## Implementation differences

The separate forecasting implementation at revision `6427f7c` interpolates the spring gap and averages the autumn pairs. The 343-target figure above applies only to the audit proposal. The implementation also uses annual consumption in eligibility screening. The 2,376 candidates describe the early audit screen only. For a prospective simulation, decide the eligibility policy using training history alone and document any changes before the main experiment.
