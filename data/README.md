# Data

The datasets are not redistributed here. `scripts/prepare_data.py` builds the layout that the code expects.

| Dataset | Source | Command |
|---|---|---|
| SMD (28 server machines) | NetManAIOps/OmniAnomaly, `ServerMachineDataset` (downloaded by the script) | `python scripts/prepare_data.py --smd` |
| MSL (27 channels), SMAP (54 channels) | NASA telemanom: `labeled_anomalies.csv` and the data archive linked from https://github.com/khundman/telemanom, packed as one zip | `python scripts/prepare_data.py --msl SML__MSL.zip --smap SML__MSL.zip` |
| Gas sensor array drift | UCI Machine Learning Repository (Vergara et al., 2012) | `python scripts/prepare_data.py --gas gas+sensor+array+drift+dataset.zip` |
| SWaT, Dec-2015 release | iTrust, Singapore University of Technology and Design, on request: https://itrust.sutd.edu.sg/ | `python scripts/prepare_data.py --swat SWaT_Dataset_Normal_v1.csv SWaT_Dataset_Attack_v0.csv` |

SWaT must not be redistributed under the iTrust licence; no SWaT data or derived per-point scores are included in this repository.

The gas script z-scores the 8 features of each sensor within every measurement, then writes two splits:
`GAS` (toluene novel) and `GAS_NH3` (ammonia novel). Training uses the five normal gases of batches 1-2; testing uses
batches 3-10 in chronological order.
