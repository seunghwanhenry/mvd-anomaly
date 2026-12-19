"""Per-sample baselines for the gas sensor array drift splits (Table 7), under the paper's label-free threshold rule:
99th percentile of each detector's scores on the last 10% of its training data.

    python scripts/gas_baselines.py          # writes results_gpu/baselines/{GAS,GAS_NH3}/<method>__gas__gas__s<seed>.json
Requires data/GAS and data/GAS_NH3 from scripts/prepare_data.py --gas.
"""
import json, os, sys
from pathlib import Path
import numpy as np
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import NearestNeighbors
from sklearn.svm import OneClassSVM

REPO = Path(__file__).resolve().parents[1]
os.chdir(REPO); sys.path.insert(0, str(REPO))
from mvd_revision import point_metrics      # same metric code as the main experiments


def gas_baselines_split(split, seeds=range(10)):
    root, out = REPO / "data" / split, REPO / "results_gpu" / "baselines" / split
    out.mkdir(parents=True, exist_ok=True)
    tr, te, lb = (np.load(root / f) for f in ("gas_train.npy", "gas_test.npy", "gas_test_label.npy"))
    mu, sd = tr.mean(0), tr.std(0); sd = np.where(sd < 1e-6, 1.0, sd)
    trz, tez = (tr - mu) / sd, (te - mu) / sd
    n_val = max(1, int(len(trz) * 0.1))

    def finish(tag, s_tr, s_te, seed):
        tau = float(np.quantile(s_tr[-n_val:], 0.99)); m = point_metrics(s_te, lb, tau)
        rec = {"tag": tag, "dataset": split, "train_entity": "gas", "test_entity": "gas", "seed": seed, "tau0": tau, **m}
        json.dump(rec, open(out / f"{tag}__gas__gas__s{seed}.json", "w"))

    for seed in seeds:                                                     # the only stochastic detector
        iso = IsolationForest(n_estimators=200, random_state=seed).fit(trz)
        finish("IsolationForest", -iso.score_samples(trz), -iso.score_samples(tez), seed)
    oc = OneClassSVM(gamma="scale", nu=0.05).fit(trz)
    finish("OCSVM", -oc.score_samples(trz), -oc.score_samples(tez), 0)
    pca = PCA(n_components=20, random_state=0).fit(trz)
    rec = lambda X: ((X - pca.inverse_transform(pca.transform(X))) ** 2).mean(1)
    finish("PCA_recon", rec(trz), rec(tez), 0)
    nn = NearestNeighbors(n_neighbors=6).fit(trz)                         # training points: skip the self-neighbour
    finish("kNN", nn.kneighbors(trz, n_neighbors=6)[0][:, -1], nn.kneighbors(tez, n_neighbors=5)[0][:, -1], 0)
    print(split, "->", out)


if __name__ == "__main__":
    for split in ("GAS", "GAS_NH3"):
        gas_baselines_split(split)
