# Causal Inference for Robotic Grasping: Structural Models, Confounding Adjustment, and Safe Grip-Force Selection

**Author:** Jong-Min Kim

**Affiliations:** - Division of Science and Mathematics, University of
Minnesota Morris, Morris, Minnesota, USA - EGADE Business School,
Tecnológico de Monterrey, Ave. Rufino Tamayo, Monterrey 66269, Mexico

## Abstract

Reliable robotic grasping requires an accurate understanding of how
control inputs influence manipulation outcomes under varying
environmental conditions. However, conventional predictive models may
produce misleading conclusions when control inputs are adaptively
assigned according to object characteristics. This study develops a
structural causal inference framework for investigating the effect of
commanded grip force on object slippage in robotic grasping. A
structural causal model is formulated to represent the relationships
among object mass, surface friction, grip force, slippage, and task
success. In particular, an adaptive force-assignment mechanism
introduces confounding through object mass, while the physical
relationship between grip force and surface friction is represented
through a multiplicative interaction. We compare three logistic
regression approaches: naive observational estimation, additive
back-door adjustment, and interaction-based back-door adjustment. Causal
effects are identified through the g-formula and empirical
standardization, with ground-truth interventional probabilities obtained
from Monte Carlo simulations. Bootstrap confidence intervals are further
employed to quantify estimation uncertainty and assess safety-oriented
grip-force selection. Simulation results based on 5,000 observational
observations demonstrate a substantial reversal between observational
and interventional relationships. The naive estimator produces a mean
absolute error (MAE) of 0.2947 and a root mean squared error (RMSE) of
0.3424, whereas the interaction-adjusted model achieves an MAE of 0.0064
and an RMSE of 0.0074. The interaction-adjusted model also substantially
outperforms the additive specification, highlighting the importance of
representing physical interactions in causal estimation. Finally, the
safety analysis reveals that none of the evaluated grip-force settings
satisfies the prespecified 10% slippage-risk threshold. These findings
demonstrate the value of structural causal modeling and back-door
adjustment for distinguishing observational associations from
intervention effects and provide a foundation for uncertainty-aware,
safety-oriented robotic manipulation.

## Keywords

Structural causal models; causal inference; back-door adjustment;
robotic grasping; grip force; object slippage; interventional analysis;
g-computation; safety-aware robotic manipulation.
