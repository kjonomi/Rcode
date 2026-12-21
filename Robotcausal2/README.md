# Adaptive Causal-Physics Learning for Safe Grip-Force Selection in Robotic Grasping under Dynamic Friction Conditions

**Jong-Min Kim**

Division of Science and Mathematics, University of Minnesota Morris,
Morris, Minnesota, USA\
EGADE Business School, Tecnológico de Monterrey, Ave. Rufino Tamayo,
Monterrey 66269, Mexico

## Overview

Safe robotic grasping requires selecting an appropriate grip force under
uncertain and potentially changing contact conditions. Variations in
surface friction can substantially alter slip risk. Consequently,
fixed-force strategies and risk models that ignore the physical state of
the contact may be inadequate in dynamic manipulation environments.

This project develops an **adaptive causal-physics framework** for safe
grip-force selection. The framework combines data-driven slip-risk
estimation, online friction-state tracking, uncertainty-aware risk
control, and actuator-capacity constraints. Its objective is to select a
feasible grip force that satisfies a prespecified slip-risk tolerance
while adapting to changing friction conditions.

## Abstract

Safe robotic grasping requires appropriate grip-force selection under
uncertain and potentially changing contact conditions. In particular,
variations in surface friction can substantially alter slip risk, making
fixed-force strategies and risk models that ignore physical-state
information inadequate for dynamic manipulation environments. This study
proposes an adaptive causal-physics framework for grip-force selection
that integrates data-driven slip-risk estimation, online friction
tracking, and actuator-capacity constraints. A logistic risk model
incorporating grip force, friction, object mass, and their interaction
is used to estimate conditional slip probabilities. Model uncertainty is
incorporated through an upper risk bound, while an exponentially
weighted moving average provides an adaptive estimate of the friction
state. The resulting controller selects grip forces subject to a
prespecified risk tolerance and physical force constraints.

Its performance is evaluated through simulation experiments involving
abrupt friction changes, gradual friction deterioration, and friction
recovery. Four strategies are compared: fixed-force, causal-only,
physics-only, and adaptive causal-physics control. The results show that
the proposed adaptive controller substantially reduces mean true slip
probability and safety-violation rates relative to fixed-force and
causal-only strategies across the examined scenarios. At an actuator
capacity of 120 N, its mean true slip probabilities are 0.0683, 0.0438,
and 0.0690 under abrupt, gradual, and recovery conditions, respectively.
Capacity-sensitivity experiments further demonstrate the importance of
actuator feasibility, while comparisons with the physics-only oracle
benchmark illustrate the potential of combining learned risk prediction
with estimated physical-state information. The findings suggest that
integrating causal risk modeling and online physical-state estimation
provides a promising approach to adaptive and safety-aware robotic
grasping. Limitations associated with friction-estimation delays, model
extrapolation, and idealized simulation assumptions are also discussed.

## Methodological Framework

The proposed controller combines four components:

1.  **Conditional slip-risk estimation.** A logistic risk model uses
    grip force, friction, object mass, and a grip-force--friction
    interaction to estimate conditional slip probabilities.
2.  **Uncertainty-aware risk assessment.** An upper risk bound accounts
    for uncertainty in the estimated slip probability and supports
    conservative force selection.
3.  **Online friction tracking.** An exponentially weighted moving
    average (EWMA) updates the estimated friction state as contact
    conditions evolve.
4.  **Constrained grip-force selection.** The controller selects a force
    that respects a prespecified risk tolerance and the actuator's
    physical force capacity.

The framework is designed to respond to changing friction while
accounting for both predicted safety risk and physical feasibility.

## Simulation Design

The simulation study examines three dynamic friction regimes:

-   **Abrupt friction change:** evaluates controller response to a
    sudden change in the contact surface's friction.
-   **Gradual friction deterioration:** evaluates adaptation as friction
    decreases over time.
-   **Friction recovery:** evaluates controller behavior when friction
    improves after a lower-friction period.

Four control strategies are compared:

  -----------------------------------------------------------------------
  Strategy                            Description
  ----------------------------------- -----------------------------------
  Fixed-force                         Uses a fixed grip-force strategy
                                      rather than adapting force to the
                                      estimated contact state.

  Causal-only                         Uses the learned slip-risk model
                                      without the full adaptive
                                      physical-state control mechanism.

  Physics-only                        Uses physical-state information as
                                      an oracle benchmark.

  Adaptive causal-physics             Combines learned risk prediction,
                                      online friction tracking,
                                      uncertainty-aware risk assessment,
                                      and actuator constraints.
  -----------------------------------------------------------------------

The experiments also examine sensitivity to actuator capacity.

## Main Findings

At an actuator capacity of **120 N**, the adaptive causal-physics
controller achieves the following mean true slip probabilities:

  Friction scenario                  Mean true slip probability
  -------------------------------- ----------------------------
  Abrupt friction change                                 0.0683
  Gradual friction deterioration                         0.0438
  Friction recovery                                      0.0690

Across the examined scenarios, the proposed controller substantially
reduces mean true slip probability and safety-violation rates relative
to fixed-force and causal-only strategies. The actuator-capacity
experiments emphasize that a controller's requested force must remain
physically feasible. The physics-only oracle comparison provides a
benchmark for assessing the value of combining learned risk prediction
with an estimated physical state.

These findings are simulation-based. They should not be interpreted as
evidence of performance on physical robotic hardware unless and until
such experiments are conducted.

## Performance Measures

The evaluation considers measures that characterize both safety and
control feasibility, including:

-   Mean true slip probability.
-   Observed slip rate.
-   Mean grip force and grip-force variability.
-   Cumulative slip risk.
-   Safety-violation rate and number of observed safety violations.
-   Friction-estimation root mean squared error (RMSE).
-   Mean predicted upper risk bound.
-   Infeasible-action rate.

Together, these measures assess risk prediction, realized safety,
adaptation quality, force usage, and compliance with actuator
constraints.

## Limitations and Scope

The framework is evaluated under simulated dynamic-friction conditions.
Several limitations should be considered when interpreting the results:

-   **Friction-estimation delay:** EWMA tracking may lag behind abrupt
    changes in the true friction state.
-   **Model extrapolation:** the fitted logistic risk model may be less
    reliable outside the range of conditions represented in its training
    data.
-   **Simulation assumptions:** idealized simulation conditions may not
    capture all sources of uncertainty in physical manipulation,
    including complex contact geometry, sensor noise, actuator dynamics,
    and unmodeled disturbances.
-   **Hardware validation:** simulation results alone do not establish
    real-world robotic performance.

Future work can investigate alternative online friction estimators, more
flexible risk models, robustness to distribution shift, and validation
on physical robotic platforms.

## Reproducibility

The numerical results reported here describe the simulation study
summarized in the project abstract. To support reproducibility, a
complete project release should include:

-   Simulation and controller source code.
-   Software and package requirements.
-   Configuration files for the friction scenarios and actuator-capacity
    experiments.
-   Random seeds and replication settings.
-   Scripts for generating tables and figures.
-   Instructions for reproducing the reported performance measures.

**Repository note:** Add the project-specific installation commands,
execution scripts, dependency versions, and output-directory
descriptions once these are finalized. No unverified commands or file
paths are specified in this README.

## Keywords

Robotic grasping; causal learning; physics-informed modeling; adaptive
control; grip-force optimization; friction estimation; slip-risk
prediction; safe robotics.
