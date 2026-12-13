# How Many Drones Can a Shared Network Track?

**Swastik Sengupta** · Research code, data and technical supplement · Version 1.1.0

[Read the supplement](Supplement.pdf) · [Inspect the fleet estimates](results/curves.csv) · [Compare update budgets](results/planning.csv) · [Check the numerical results](results/crosschecks.json)

A fixed update service takes longer to revisit each drone as a fleet grows. The ground service must then allow more space for each drone's possible motion. We solve for the fleet size at which the required area reaches the available area.

![A half-second-old position leaves a ten-meter radius of uncertainty. A two-second-old position leaves forty meters. At each delivery the information age drops back to the delivery delay.](figures/age.png)

## What the model predicts

When the uncertainty radius grows as age to power *q* in *d* spatial dimensions, the exponent for the fleet upper bound is **qd/(1 + qd)** under the assumptions in Supplement S2. The spacing calculation is a necessary area test. It cannot certify safe flight or construct routes.

In a single layer, doubling a fleet in the ideal position-only model takes about **2.83 times** the total update rate. The corresponding factor is **2.38** when velocity is reported and acceleration limits prediction error. These factors require negligible fixed terms. The experiment uses a 190 m fixed allowance and a switch back to the speed bound at eight seconds. It does not isolate the second power law.

![Fleet thresholds and area limits across eight service rates in the 16 square kilometer experiment.](figures/fleet.png)

The symbols estimate where a controller reaches **0.5 close approaches per aircraft-hour** in simulation. A pair counts once on entry within 30 m. The dashed curves apply a separate nonoverlap rule. The solid curves fit the controller using four rates and a current-state control. Each square tests a rate withheld from fitting.

| At 200 completed updates/s | Position only | Position plus velocity |
|---|---:|---:|
| Continuous spacing upper bound, drones | 376.4 | 499.5 |
| Estimated simulation threshold, drones | 406.6 | 609.9 |
| Fitted prediction, drones | 425.8 | 693.1 |

Seven seeds quantify variation within this design. The thresholds are interpolated. All rates refer to the entire fleet unless labeled per drone. The event threshold is an experimental comparison point, never an operating recommendation.

## Reproduce the analysis

Use Python 3.12 in a fresh environment. Run these commands in the repository root. The first check uses only the standard library.

~~~sh
python reproduce.py --verify-only
python -m pip install -r requirements.txt
python reproduce.py
~~~

The first command verifies the distributed snapshot against [SHA256SUMS](SHA256SUMS). The last command checks the archived inputs, rebuilds the numeric results and vector figures, and runs independent checks. Use ordinary Python with assertions enabled. Floating-point rounding, line endings and PDF library versions can change generated file hashes. The numerical checks use tolerances.

Expected results include **1,066 episodes**, **128** fleet and rate combinations across both report types, **16** estimated crossings, and **16** chronological pair-count checks. Mean absolute errors on the four withheld rates are 3.03% and 7.93%. The [summary](results/summary.json) also reports the simpler comparison fit, alternate event thresholds, time-step shifts and uncertainty intervals.

The package uses archived simulation summaries. No names, locations or telemetry of real operators are inputs. Reanalysis reconstructs the delivery schedule from the archived settings. It does not create additional flight runs.

## Find the evidence

| Question | Files | Supplement |
|---|---|---|
| How do we obtain the bound and the two exponents? | [Derivation](Supplement.pdf) and [numerical checks](code/check.py) | S1–S3 |
| Which constraint dominates at each rate? | [Selected test fleets](results/regimes.csv) and [all tested fleets](results/all_grid.csv) | S4 |
| Does the simulated timing law stay uniform? | [Grid diagnostics](results/age_audit.csv) and [independent slot counts](code/age_audit.py) | S4 |
| How did calibration transfer to other rates? | [Crossings and predictions](results/curves.csv) and [intervals](results/summary.json) | S5 |
| How sensitive are the estimates to the controller step? | [Additional fine-step records](data/timestep_capacity.json) | S6 |
| What rate does a target fleet need? | [Total and per-drone rates](results/planning.csv) | S6 |
| How were the charts drawn? | [Plotting code](code/figures.py), [age](figures/age.pdf) and [fleet](figures/fleet.pdf) | S6 |

### Data conventions

- [sweep.json](data/sweep.json) holds 896 main runs, 56 current-state controls, six timing checks and 24 short time-step runs. The fine-step file contributes 84 more runs. Each run includes its seed, fleet size, measured ages, delivery counts and event counts. These are summaries, not second-by-second trajectories.
- In the archived code, `position` uses the last reported location. `intent` adds the reported velocity and a known acceleration bound. It does not include a flight plan. `los_events` counts pair entries. `los_per_ac_hour` divides this count by aircraft-hours of exposure.
- In the regime tables, `mu` counts updates/s, `N` counts drones, `R` divides mean pair uncertainty by 190 m, and `budget` names the larger term. `AA`, `AS` and `SS` are fractions of unordered pairs across scored ticks using two acceleration bounds, one of each, or two speed bounds. The nearest fleet is the tested size closest to the crossing. The fractions describe all pairs, including distant ones.
- In the curves table, `screen` is the continuous area limit, `crossing` the estimated simulator threshold, `fit` the controller prediction and `power` the comparison regression. The script enumerates all 1,716 distinct count patterns for the 823,543 ordered bootstrap draws of seven seeds. Fitting uses 6.25, 25, 100 and 400 updates/s. Testing uses 12.5, 50, 200 and 800.
- [reanalyze.py](code/reanalyze.py) calculates results from the episode summaries. The archived [analysis](original/analysis.json) supplies cross-checks on point estimates. The archived procedure used a sampled bootstrap. Use [results](results) for the enumerated intervals.

### Testing the age assumption

The continuous formula uses a uniform observation within a cycle. The controller reads batches every 0.2 s. The [clock audit](results/age_audit.csv) compares all 128 settings with a continuous cycle at the same fleet size and update rate. The comparison uses the second age moment for position and the fourth for the quadratic prediction model. The latter describes timing even where the speed limit takes over.

| Largest absolute relative change | Position only | With velocity |
|---|---:|---:|
| Age moment at the 16 selected settings | 1.37% | 1.86% |
| Age moment across all 128 settings | 14.37% | 19.36% |
| Mean protective area across all 128 settings | 0.552% | 0.041% |

The two percentage columns in the CSV are signed relative to the continuous model. The cdf_gap column gives the maximum absolute difference in cumulative probability over normalized age. The area comparison includes the 95 m baseline radius and the switch at eight seconds. It holds fleet size fixed. It does not bound the controller's error.

### Optional trajectory simulation

To rerun the original, more expensive simulator, use a separate Python 3.12 environment. See the [original environment](original/environment.txt).

~~~sh
python -m pip install -r original/requirements.txt
python original/sweep.py
python original/refine_timestep_capacity.py
python original/analyze.py
~~~

These scripts write to `out/` and leave `data/` intact. They use the original analysis conventions. Compare their point estimates with `original/analysis.json`. The default reconstruction always reads the archived inputs. To regenerate the optional PNG previews from the vector PDFs, use Poppler.

~~~sh
pdftoppm -scale-to 2100 -singlefile -png figures/age.pdf figures/age
pdftoppm -scale-to 2100 -singlefile -png figures/fleet.pdf figures/fleet
~~~

## Attribution

[Citation metadata](CITATION.cff) identifies this software and dataset. Cite the commit you used for a precise snapshot. The archived simulator and input data are preserved as supplied.
