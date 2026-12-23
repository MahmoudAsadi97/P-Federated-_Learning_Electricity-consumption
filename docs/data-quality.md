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

## Household eligibility · Howest subquestion 5

[Step 1.4](../notebooks/02_household_eligibility.ipynb) compares one, seven, fourteen and thirty consecutive days with both channels zero. The respective inactivity counts are 23, 16, 12 and 5. Seven days matches the forecasting history. This is a review threshold, not evidence of vacancy.

Seven solar-labelled meters lack injection in at least one of the first nine months. One non-solar meter records injection. File categories are supplied annual metadata. No additional behavioural screening uses October–December. Keep all 24 cases available for review during exploratory analysis.

For planning, reserve two additional development places per group, separate from the 20 federation and five unseen places. The smallest group has 292 unflagged meters. No assignment has been made.
