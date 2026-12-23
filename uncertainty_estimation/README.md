# Powder-Averaged Uncertainty Estimation

### [`step4_powder_averaged_per_track_uncertainty.py`](./step4_powder_averaged_per_track_uncertainty.py)
Fits each per-atom TCF independently at every angle in the 10-point grid, powder-averages T<sub>1</sub>(θ), T<sub>2</sub>(θ) sequence for each Xe atom, and reports the standard error of the mean of these per-atom powder averages across atoms as the uncertainty on the reported T<sub>1</sub>, T<sub>2</sub>.

This is a distinct calculation from [`powder_averaged_relaxation/step2f_powder_averaged_relaxation.py`](../powder_averaged_relaxation/step2f_powder_averaged_relaxation.py), which pools all per-atom TCFs before fitting (the lower-noise point estimate). This script never pools, fitting every per-atom TCF separately (the uncertainty estimate).

```bash
python step4_powder_averaged_per_track_uncertainty.py \
    --assembled ./cnt_10_0_u23_Xe4_10ns_assembled.npz \
    --n-angles 10 \
    --fit-max-lag-ps 3000 \
    --b0-fields 9.4 14.1 \
    --out ./cnt_10_0_u23_Xe4_10ns_powder_relaxation_per_track.npz
```

Run after [`preprocessing_and_tcf/`](../preprocessing_and_tcf/), alongside [`powder_averaged_relaxation/`](../powder_averaged_relaxation/).

### [`step5_block_averaging.py`](./step5_block_averaging.py)
Gives the uncertainties reported in the paper. Divides the trajectory into five consecutive blocks of 2 ns, calculates powder-averaged T<sub>1</sub>, T<sub>2</sub> for each block, and obtains the standard error of the mean from the relaxation rates of the blocks. It replaces the uncertainty over the Xe atoms from step 4, which is too small when the atoms are few or when their dynamics are correlated, as in the (10,0) SWCNT.

```bash
python step5_block_averaging.py \
    --assembled ./cnt_10_0_u23_Xe4_10ns_assembled.npz \
    --powder ./cnt_10_0_u23_Xe4_10ns_powder_relaxation.npz \
    --update-per-track ./cnt_10_0_u23_Xe4_10ns_powder_relaxation_per_track.npz \
    --out ./cnt_10_0_u23_Xe4_10ns_block_uncertainty.npz
```

Run after step 4 and [`powder_averaged_relaxation/`](../powder_averaged_relaxation/).
