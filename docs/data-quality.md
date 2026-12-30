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

## Open question, with a proposed answer

Seven days of history permit a prediction but provide no complete labelled training example for this input length. In the unseen-household experiment, one week of own data therefore means the shared model without fine-tuning. This is line 4 of the [deviations](deviations.md). The coach still has to agree.

## Household eligibility · Howest subquestion 5

[Step 1.4](../notebooks/02_household_eligibility.ipynb) compares one, seven, fourteen and thirty consecutive days with both channels zero. The respective inactivity counts are 23, 16, 12 and 5. Seven days matches the forecasting history. This is a review threshold, not evidence of vacancy.

Seven solar-labelled meters lack injection in at least one of the first nine months. One non-solar meter records injection. File categories are supplied annual metadata. No additional behavioural screening uses October–December. Keep all 24 cases available for review during exploratory analysis.

For planning, reserve two additional development places per group, separate from the 20 federation and five unseen places. The smallest group has 292 unflagged meters. The assignment was made afterwards, see below.

## Decision · flagged meters are left out

Proposed in the day-by-day plan of the AI assistant (not in this repository) and applied in the draw of 29 December 2026. The rule looks at January to September only, and no forecast error played a part in it. The 24 flagged meters stay in the raw data, but they cannot be drawn. The complete list with the reason per meter is [flagged_meters.csv](../data/flagged_meters.csv). It equals the 24 rows with `review` = True in `notebooks/audit_1_4/eligibility.csv`, a local file that Step 1.4 writes. No case got a decision of its own: the same rule leaves out all 24.

| Group | Seven silent days or more | Injection does not fit the group | Left out |
|---|---|---|---|
| enkel_ZP | 0 | 2 | 2 |
| geen_ZP | 3 | 0 | 3 |
| WP_met_ZP | 0 | 3 | 3 |
| WP_geen_ZP | 3 | 0 | 3 |
| EV_met_ZP | 0 | 1 | 1 |
| EV_geen_ZP | 3 | 0 | 3 |
| WP_EV_met_ZP | 0 | 1 | 1 |
| WP_EV_geen_ZP | 7 | 1 | 8 |
| All | 16 | 8 | 24 |

A silent week gives an input window without information. An injection pattern that does not fit the group would blur the comparison per household type. The price of this choice: the results hold for homes without a silent week and with injection that fits the solar label, both checked from January to September. The labels for heat pump and vehicle were not checked with the readings. The study does not measure how the models behave in an empty home.

The rule does not look at October to December. In these months 9 more meters stop fitting the solar label of their group. One of them was drawn: meter 671, a development household with a heat pump and solar panels, has no injection after 15 October. It stays in, because the list is not drawn again. Without it, the order of the four candidate models by mean error is the same, and the MLP stays the choice.

From the other 2,376 meters, one draw with a fixed seed took 27 per group: 20 for the federation, five unseen households and two for development. The result is [households.csv](../data/households.csv). Two earlier ideas were dropped. No scaler is fitted per client, because each window is divided by the mean absolute load of its own seven input days. Step 1.5 on early usage profiles is skipped, because no part of the contract depends on it. All rules are in the [protocol](protocol.md).
