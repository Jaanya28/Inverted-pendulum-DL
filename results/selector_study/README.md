# Completed estimator and selector study

**Outcome:** All planned clean/noisy and gyro/no-gyro reference runs are complete. The mixed-trained TCN has higher joint test error than the validation-selected fixed candidate in 4 of 4 evaluation conditions. A working selector is not automatically an accuracy improvement; use the baseline comparisons below to assess it.

Matched neural-model winners by joint error: A, augmented training, noise test: GRU; A, clean training, clean test: GRU; B, augmented training, noise test: LSTM; B, clean training, clean test: GRU. These are single-seed, existing-dataset findings.

A includes gyro; B physically excludes gyro from estimators and selector inputs. Clean/noise are evaluation conditions; clean/augmented are estimator training regimes. Noise is Gaussian: acceleration SD 0.15 m/s² and gyro SD 0.03 rad/s. No-noise does not mean no-gyro.

## Individual models

Matched reference runs use episodes 1–3 for training, 4 for early stopping, 5 for testing. Four architectures × two sensor subsets × two training regimes = 16 runs. Existing historical results are preserved; these new checkpoints use a common architecture width, budget and pipeline for a comparable reference. One model seed, three noise realizations; noise repetitions are not independent trajectories.

| subset | training | condition | model | theta_rmse | omega_rmse | theta_mae | omega_mae | joint_mse |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| A | augmented | clean | GRU | 0.001743694 | 0.004732863 | 0.0008759374 | 0.002036906 | 0.0002189945 |
| A | augmented | clean | LSTM | 0.001706195 | 0.003223257 | 0.001330886 | 0.002597945 | 0.0001524754 |
| A | augmented | clean | MLP | 0.02218585 | 0.005280722 | 0.01832224 | 0.004194643 | 0.01683771 |
| A | augmented | clean | RNN | 0.002811255 | 0.003578584 | 0.002234458 | 0.002810998 | 0.0003342843 |
| A | augmented | noise | GRU | 0.002899322 | 0.01012042 | 0.002085942 | 0.007557788 | 0.0008156466 |
| A | augmented | noise | LSTM | 0.003208414 | 0.01017729 | 0.002540807 | 0.008111534 | 0.0008856731 |
| A | augmented | noise | MLP | 0.02254456 | 0.03040484 | 0.01870365 | 0.02426455 | 0.02202017 |
| A | augmented | noise | RNN | 0.004637653 | 0.01216912 | 0.003719837 | 0.009689952 | 0.001500497 |
| A | clean | clean | GRU | 0.000401287 | 0.0007679157 | 0.0003202194 | 0.0006340949 | 8.511925e-06 |
| A | clean | clean | LSTM | 0.00059672 | 0.001103865 | 0.0004379212 | 0.0008818931 | 1.83798e-05 |
| A | clean | clean | MLP | 0.01235162 | 0.003717323 | 0.008153136 | 0.002812433 | 0.005245669 |
| A | clean | clean | RNN | 0.001566911 | 0.001741276 | 0.001291846 | 0.001453838 | 9.895376e-05 |
| A | clean | noise | GRU | 0.01447042 | 0.02299967 | 0.01171821 | 0.01793948 | 0.00984377 |
| A | clean | noise | LSTM | 0.02717557 | 0.0441213 | 0.02172649 | 0.03321143 | 0.03516447 |
| A | clean | noise | MLP | 0.1141276 | 0.04400792 | 0.07418593 | 0.03308479 | 0.4522225 |
| A | clean | noise | RNN | 0.02380436 | 0.0303603 | 0.01861793 | 0.02374806 | 0.02401863 |
| B | augmented | clean | GRU | 0.001834084 | 0.01089747 | 0.001323037 | 0.006353326 | 0.0007284125 |
| B | augmented | clean | LSTM | 0.002231428 | 0.007786897 | 0.001704077 | 0.006247009 | 0.0004825451 |
| B | augmented | clean | MLP | 0.02451292 | 0.2959479 | 0.0202697 | 0.2479593 | 0.4734623 |
| B | augmented | clean | RNN | 0.008386818 | 0.0387964 | 0.006751915 | 0.03014772 | 0.01017183 |
| B | augmented | noise | GRU | 0.002241577 | 0.01223863 | 0.001703584 | 0.007732796 | 0.0009454424 |
| B | augmented | noise | LSTM | 0.002629605 | 0.01044963 | 0.002035367 | 0.008176659 | 0.0008001149 |
| B | augmented | noise | MLP | 0.02456497 | 0.3010824 | 0.02036154 | 0.2503534 | 0.4894085 |
| B | augmented | noise | RNN | 0.009011478 | 0.04164716 | 0.007281737 | 0.03225076 | 0.01172856 |
| B | clean | clean | GRU | 0.00112156 | 0.004117989 | 0.0008168639 | 0.003050009 | 0.0001303857 |
| B | clean | clean | LSTM | 0.001500283 | 0.007695622 | 0.001088423 | 0.004698112 | 0.0003826999 |
| B | clean | clean | MLP | 0.0224834 | 0.2041467 | 0.01771978 | 0.1673925 | 0.2327361 |
| B | clean | clean | RNN | 0.006173519 | 0.02609401 | 0.004819139 | 0.01936243 | 0.004814909 |
| B | clean | noise | GRU | 0.03485933 | 0.1952578 | 0.02658417 | 0.1531903 | 0.2385561 |
| B | clean | noise | LSTM | 0.03321087 | 0.1799029 | 0.02521669 | 0.1344132 | 0.2049229 |
| B | clean | noise | MLP | 0.05940866 | 0.5406275 | 0.04452448 | 0.428623 | 1.631765 |
| B | clean | noise | RNN | 0.04157432 | 0.2114712 | 0.03151436 | 0.1598283 | 0.2903808 |

## Selector

To separate the two training stages, eight additional experts (four per sensor subset) use only episodes 1–2, with a fixed training budget and noise augmentation. EKF covariances use only those episodes and the specified noise variances. These are different models from the individual-study checkpoints.

The clean-only and mixed selectors both use the same frozen augmented expert bundle. Selector training uses episode 3, early stopping and switching thresholds use episode 4, and final scoring uses episode 5. Clean-only versus mixed refers to selector training, not to which candidate checkpoint is used. Noise RNG seeds are distinct across splits. With three noise trials, the mixed training and validation mixtures are 25% clean and 75% noisy samples. Angle errors use the original unwrapped joint angle.

The TCN uses two causal kernel-3 convolutions (16 channels, dilations 1 and 2), a seven-sample history, and five predicted log(1 + standardized error) scores. It sees current/past sensor inputs, previous torque and all five predicted state pairs. It never receives truth, condition labels, timestamps or episode IDs. It chooses both outputs from one estimator.

BestFixed is selected using validation errors. Oracle uses ground truth to select the best state pair per timestamp and is an evaluation-only lower bound, never deployable. Switching thresholds and holding times are selected on validation data with an explicit 0.001 switching-frequency penalty.

| subset | selector_training | condition | method | theta_rmse | omega_rmse | joint_mse | switches |
| --- | --- | --- | --- | --- | --- | --- | --- |
| A | clean | clean | BestFixed | 1.16672e-05 | 3.658343e-05 | 1.145049e-08 | 0 |
| A | clean | clean | EKF | 1.16672e-05 | 3.658343e-05 | 1.145049e-08 | 0 |
| A | clean | clean | EKF_clean_reference | 2.187737e-06 | 6.695806e-07 | 1.644506e-10 | 0 |
| A | clean | clean | GRU | 0.002219605 | 0.005962495 | 0.0003485743 | 0 |
| A | clean | clean | LSTM | 0.006177847 | 0.008903081 | 0.001698103 | 0 |
| A | clean | clean | MLP | 0.02241178 | 0.008210987 | 0.01736238 | 0 |
| A | clean | clean | Oracle | 1.16672e-05 | 3.658343e-05 | 1.145049e-08 | 0 |
| A | clean | clean | RNN | 0.004977157 | 0.005856763 | 0.001014567 | 0 |
| A | clean | clean | ResidualRule | 0.000806624 | 0.000764753 | 2.503261e-05 | 32 |
| A | clean | clean | TCN | 0.002219605 | 0.005962495 | 0.0003485743 | 0 |
| A | clean | noise | BestFixed | 0.002179929 | 0.008966207 | 0.0005742086 | 0 |
| A | clean | noise | EKF | 0.002179929 | 0.008966207 | 0.0005742086 | 0 |
| A | clean | noise | EKF_clean_reference | 2.100925 | 0.02691797 | 224.1166 | 0 |
| A | clean | noise | GRU | 0.002957698 | 0.01091387 | 0.0009089877 | 0 |
| A | clean | noise | LSTM | 0.006139319 | 0.01297681 | 0.002146334 | 0 |
| A | clean | noise | MLP | 0.02274613 | 0.03076515 | 0.02236604 | 0 |
| A | clean | noise | Oracle | 0.001645768 | 0.006676508 | 0.0003213581 | 708 |
| A | clean | noise | RNN | 0.005444523 | 0.01160691 | 0.001695094 | 0 |
| A | clean | noise | ResidualRule | 0.0171067 | 0.02462598 | 0.01301455 | 242.6667 |
| A | clean | noise | TCN | 0.002957229 | 0.01091606 | 0.0009091099 | 18 |
| A | mixed | clean | BestFixed | 1.16672e-05 | 3.658343e-05 | 1.145049e-08 | 0 |
| A | mixed | clean | EKF | 1.16672e-05 | 3.658343e-05 | 1.145049e-08 | 0 |
| A | mixed | clean | EKF_clean_reference | 2.187737e-06 | 6.695806e-07 | 1.644506e-10 | 0 |
| A | mixed | clean | GRU | 0.002219605 | 0.005962495 | 0.0003485743 | 0 |
| A | mixed | clean | LSTM | 0.006177847 | 0.008903081 | 0.001698103 | 0 |
| A | mixed | clean | MLP | 0.02241178 | 0.008210987 | 0.01736238 | 0 |
| A | mixed | clean | Oracle | 1.16672e-05 | 3.658343e-05 | 1.145049e-08 | 0 |
| A | mixed | clean | RNN | 0.004977157 | 0.005856763 | 0.001014567 | 0 |
| A | mixed | clean | ResidualRule | 0.000806624 | 0.000764753 | 2.503261e-05 | 32 |
| A | mixed | clean | TCN | 0.002214938 | 0.005961323 | 0.0003478016 | 2 |
| A | mixed | noise | BestFixed | 0.002179929 | 0.008966207 | 0.0005742086 | 0 |
| A | mixed | noise | EKF | 0.002179929 | 0.008966207 | 0.0005742086 | 0 |
| A | mixed | noise | EKF_clean_reference | 2.100925 | 0.02691797 | 224.1166 | 0 |
| A | mixed | noise | GRU | 0.002957698 | 0.01091387 | 0.0009089877 | 0 |
| A | mixed | noise | LSTM | 0.006139319 | 0.01297681 | 0.002146334 | 0 |
| A | mixed | noise | MLP | 0.02274613 | 0.03076515 | 0.02236604 | 0 |
| A | mixed | noise | Oracle | 0.001645768 | 0.006676508 | 0.0003213581 | 708 |
| A | mixed | noise | RNN | 0.005444523 | 0.01160691 | 0.001695094 | 0 |
| A | mixed | noise | ResidualRule | 0.0171067 | 0.02462598 | 0.01301455 | 242.6667 |
| A | mixed | noise | TCN | 0.002932521 | 0.01091989 | 0.0009053958 | 21.33333 |
| B | clean | clean | BestFixed | 0.0009770897 | 0.003956984 | 0.000112352 | 0 |
| B | clean | clean | EKF | 0.0009770897 | 0.003956984 | 0.000112352 | 0 |
| B | clean | clean | EKF_clean_reference | 0.0004559991 | 0.001872826 | 2.496708e-05 | 0 |
| B | clean | clean | GRU | 0.004550084 | 0.02587961 | 0.004123669 | 0 |
| B | clean | clean | LSTM | 0.004296156 | 0.01834525 | 0.002344988 | 0 |
| B | clean | clean | MLP | 0.02453825 | 0.2985481 | 0.475831 | 0 |
| B | clean | clean | Oracle | 0.0009512123 | 0.003635144 | 9.817612e-05 | 127 |
| B | clean | clean | RNN | 0.01392796 | 0.06525178 | 0.02832841 | 0 |
| B | clean | clean | ResidualRule | 0.002526433 | 0.01141407 | 0.0008819502 | 168 |
| B | clean | clean | TCN | 0.003990003 | 0.02290384 | 0.003219849 | 25 |
| B | clean | noise | BestFixed | 34.99074 | 5.289907 | 58368.63 | 0 |
| B | clean | noise | EKF | 34.99074 | 5.289907 | 58368.63 | 0 |
| B | clean | noise | EKF_clean_reference | 2.15845 | 0.3895016 | 447.267 | 0 |
| B | clean | noise | GRU | 0.004480075 | 0.024759 | 0.003813235 | 0 |
| B | clean | noise | LSTM | 0.004998782 | 0.02089114 | 0.00307733 | 0 |
| B | clean | noise | MLP | 0.02451482 | 0.3015325 | 0.4849441 | 0 |
| B | clean | noise | Oracle | 0.002968308 | 0.01313205 | 0.001182477 | 484.3333 |
| B | clean | noise | RNN | 0.01446343 | 0.06905639 | 0.03146423 | 0 |
| B | clean | noise | ResidualRule | 0.02120216 | 0.1944131 | 0.2097171 | 274 |
| B | clean | noise | TCN | 32.09937 | 4.21337 | 57302.35 | 66 |
| B | mixed | clean | BestFixed | 0.004296156 | 0.01834525 | 0.002344988 | 0 |
| B | mixed | clean | EKF | 0.0009770897 | 0.003956984 | 0.000112352 | 0 |
| B | mixed | clean | EKF_clean_reference | 0.0004559991 | 0.001872826 | 2.496708e-05 | 0 |
| B | mixed | clean | GRU | 0.004550084 | 0.02587961 | 0.004123669 | 0 |
| B | mixed | clean | LSTM | 0.004296156 | 0.01834525 | 0.002344988 | 0 |
| B | mixed | clean | MLP | 0.02453825 | 0.2985481 | 0.475831 | 0 |
| B | mixed | clean | Oracle | 0.0009512123 | 0.003635144 | 9.817612e-05 | 127 |
| B | mixed | clean | RNN | 0.01392796 | 0.06525178 | 0.02832841 | 0 |
| B | mixed | clean | ResidualRule | 0.002526433 | 0.01141407 | 0.0008819502 | 168 |
| B | mixed | clean | TCN | 0.004550084 | 0.02587961 | 0.004123669 | 0 |
| B | mixed | noise | BestFixed | 0.004998782 | 0.02089114 | 0.00307733 | 0 |
| B | mixed | noise | EKF | 34.99074 | 5.289907 | 58368.63 | 0 |
| B | mixed | noise | EKF_clean_reference | 2.15845 | 0.3895016 | 447.267 | 0 |
| B | mixed | noise | GRU | 0.004480075 | 0.024759 | 0.003813235 | 0 |
| B | mixed | noise | LSTM | 0.004998782 | 0.02089114 | 0.00307733 | 0 |
| B | mixed | noise | MLP | 0.02451482 | 0.3015325 | 0.4849441 | 0 |
| B | mixed | noise | Oracle | 0.002968308 | 0.01313205 | 0.001182477 | 484.3333 |
| B | mixed | noise | RNN | 0.01446343 | 0.06905639 | 0.03146423 | 0 |
| B | mixed | noise | ResidualRule | 0.02120216 | 0.1944131 | 0.2097171 | 274 |
| B | mixed | noise | TCN | 0.004480075 | 0.024759 | 0.003813235 | 0 |

ResidualRule uses a fixed 5% margin and 10-sample minimum hold, selecting by sensor residuals normalized by the noise-aware EKF measurement variances. It never sees true states. EKF_clean_reference is calibrated on episodes 1–2 without added noise; it is an additional reference, not one of the five candidates, so the five-candidate oracle need not beat it.

## Interpretation

See `selector_effect.csv` for the percentage change in joint error versus BestFixed (negative is improvement), and `selector_usage.csv` for the selected-model frequencies. A selector is useful only if it improves over the best fixed candidate on held-out conditions. A model that always picks EKF may be the correct outcome on clean simulator data. The table reports actual results without assuming the learned selector wins.

Episode 5 has been examined in earlier work, so this remains an exploratory benchmark, not a newly blinded evaluation. Five similar trajectories, exact clean gyro velocity, original geometry and episode-1 provenance limitations remain. No claim is made about real hardware, sensor dropout, bias, new dynamics, closed-loop stability or universal architecture superiority.

Run `python -m models.selector.experiment` to reproduce the experiment and `python -m models.selector.report` to regenerate this report. Checkpoints and normalization are self-contained. `models.selector.inference.SelectedEstimator` runs the frozen five-model pipeline and selector without ground truth.
