"""Prepare every dataset used in the paper under <repo>/data/ (run once, from any folder).

    python scripts/prepare_data.py --smd
    python scripts/prepare_data.py --msl SML__MSL.zip --smap SML__MSL.zip       # NASA telemanom archive
    python scripts/prepare_data.py --gas "gas+sensor+array+drift+dataset.zip"   # UCI gas sensor array drift
    python scripts/prepare_data.py --swat SWaT_Dataset_Normal_v1.csv SWaT_Dataset_Attack_v0.csv

Output layout (read by mvd_revision.py and baseline_worker.py):
    data/SMD/{train,test,test_label}_<machine>.txt
    data/{MSL,SMAP}/<channel>_{train,test,test_label}.npy
    data/GAS/gas_{train,test,test_label,test_batch}.npy        (toluene novel)
    data/GAS_NH3/gas_{train,test,test_label,test_batch}.npy    (ammonia novel)
    data/SWaT51/SWaT_{train,test,test_label}.npy and columns.txt
SWaT is distributed by iTrust (SUTD) on request and must not be redistributed.
"""
import argparse, ast, io, os, re, urllib.request, zipfile
from pathlib import Path
import numpy as np, pandas as pd

DATA = Path(__file__).resolve().parents[1] / "data"
SMD_MACHINES = [f"machine-1-{i}" for i in range(1, 9)] + [f"machine-2-{i}" for i in range(1, 10)] + [f"machine-3-{i}" for i in range(1, 12)]
GAS_NAMES = {1: "Ethanol", 2: "Ethylene", 3: "Ammonia", 4: "Acetaldehyde", 5: "Acetone", 6: "Toluene"}


def prep_smd(root=DATA / "SMD"):
    """Download the 28 SMD machines (train / test / test_label) from the OmniAnomaly repository."""
    root.mkdir(parents=True, exist_ok=True)
    base = "https://raw.githubusercontent.com/NetManAIOps/OmniAnomaly/master/ServerMachineDataset"
    for m in SMD_MACHINES:
        for sub in ("train", "test", "test_label"):
            fn = root / f"{sub}_{m}.txt"
            if not fn.exists():
                urllib.request.urlretrieve(f"{base}/{sub}/{m}.txt", fn)
    print("SMD machines:", len(SMD_MACHINES))


def prep_telemanom(zip_path, spacecraft, root):
    """Extract MSL or SMAP channels from the telemanom archive (data/data/{train,test}/<id>.npy + labeled_anomalies.csv).
    Channels with several label rows (SMAP P-2) have their anomaly sequences merged."""
    root.mkdir(parents=True, exist_ok=True)
    z = zipfile.ZipFile(zip_path)
    la = pd.read_csv(io.BytesIO(z.read("labeled_anomalies.csv")))
    ids = []
    for cid, grp in la[la.spacecraft == spacecraft].groupby("chan_id"):
        trn = np.load(io.BytesIO(z.read(f"data/data/train/{cid}.npy"))).astype(np.float32)
        tst = np.load(io.BytesIO(z.read(f"data/data/test/{cid}.npy"))).astype(np.float32)
        lab = np.zeros(len(tst), np.int64)
        for seqs in grp.anomaly_sequences:
            for a, b in ast.literal_eval(seqs):
                lab[a:b + 1] = 1
        np.save(root / f"{cid}_train.npy", trn); np.save(root / f"{cid}_test.npy", tst); np.save(root / f"{cid}_test_label.npy", lab)
        ids.append(cid)
    print(f"{spacecraft} channels:", len(ids))


def prep_gas_drift(zip_path, root, normal_gases, train_batches=(1, 2), test_batches=tuple(range(3, 11))):
    """Gas sensor array drift (UCI): one measurement = 16 sensors x 8 features. Each sensor's 8 features are z-scored within
    the measurement (removes the concentration-dependent response magnitude). Training set: normal gases of batches 1-2;
    test set: all measurements of batches 3-10 in chronological order, label 1 = the gas left out of `normal_gases`."""
    root.mkdir(parents=True, exist_ok=True)
    z = zipfile.ZipFile(zip_path)
    inner = [n for n in z.namelist() if n.lower().endswith(".zip")]
    if not any(re.search(r"batch\d+\.dat$", n) for n in z.namelist()) and inner:       # UCI wraps the batches in a nested zip
        z = zipfile.ZipFile(io.BytesIO(z.read(inner[0])))
    files = {int(re.search(r"batch(\d+)\.dat", n).group(1)): n for n in z.namelist() if re.search(r"batch\d+\.dat$", n)}
    X, y, b = [], [], []
    for k in sorted(files):
        for line in z.read(files[k]).decode().splitlines():
            tok = line.split()
            if not tok:
                continue
            lab = int(tok[0].split(";")[0]) if ";" in tok[0] else int(tok[0])
            feats = np.zeros(128, np.float32)
            for t in tok[1:]:
                i, v = t.split(":"); feats[int(i) - 1] = float(v)
            X.append(feats); y.append(lab); b.append(k)
    X, y, b = np.stack(X), np.array(y), np.array(b)
    S = X.reshape(len(X), 16, 8)
    sd = S.std(2, keepdims=True); sd = np.where(sd < 1e-12, 1.0, sd)
    X = ((S - S.mean(2, keepdims=True)) / sd).reshape(len(X), 128).astype(np.float32)
    is_norm = np.isin(y, normal_gases)
    tr = X[np.isin(b, train_batches) & is_norm]
    te_mask = np.isin(b, test_batches); order = np.argsort(b[te_mask], kind="stable")
    te, te_lab, te_b = X[te_mask][order], (~is_norm[te_mask][order]).astype(np.int64), b[te_mask][order]
    np.save(root / "gas_train.npy", tr); np.save(root / "gas_test.npy", te)
    np.save(root / "gas_test_label.npy", te_lab); np.save(root / "gas_test_batch.npy", te_b)
    novel = [GAS_NAMES[g] for g in GAS_NAMES if g not in normal_gases]
    print(f"{root.name}: train {tr.shape}, test {te.shape}, novel {novel}, anomaly ratio {te_lab.mean():.3f}")


def prep_swat_official(normal_csv, attack_csv, root=DATA / "SWaT51"):
    """Official iTrust Dec-2015 files: SWaT_Dataset_Normal_v1.csv (one stage-header row) and SWaT_Dataset_Attack_v0.csv."""
    root.mkdir(parents=True, exist_ok=True)
    def read(path, skip):
        df = pd.read_csv(path, skiprows=skip, dtype=str, low_memory=False)
        df.columns = [c.strip() for c in df.columns]
        X = df.iloc[:, 1:52].apply(lambda s: pd.to_numeric(s.str.strip(), errors="coerce")).to_numpy(np.float32)
        lab = (df["Normal/Attack"].str.strip().str.lower() == "attack").to_numpy(np.int64) if "Normal/Attack" in df.columns else None
        return df.columns[1:52].tolist(), X, lab
    ctr, Xtr, _ = read(normal_csv, 1); cte, Xte, lab = read(attack_csv, 0)
    assert ctr == cte and not np.isnan(Xtr).any() and not np.isnan(Xte).any()
    np.save(root / "SWaT_train.npy", Xtr); np.save(root / "SWaT_test.npy", Xte); np.save(root / "SWaT_test_label.npy", lab)
    (root / "columns.txt").write_text("\n".join(ctr))
    print("SWaT train", Xtr.shape, "test", Xte.shape, "anomaly ratio", round(float(lab.mean()), 4))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--smd", action="store_true")
    ap.add_argument("--msl", metavar="ZIP"); ap.add_argument("--smap", metavar="ZIP")
    ap.add_argument("--gas", metavar="ZIP"); ap.add_argument("--swat", nargs=2, metavar=("NORMAL_CSV", "ATTACK_CSV"))
    a = ap.parse_args()
    if a.smd: prep_smd()
    if a.msl: prep_telemanom(a.msl, "MSL", DATA / "MSL")
    if a.smap: prep_telemanom(a.smap, "SMAP", DATA / "SMAP")
    if a.gas:
        prep_gas_drift(a.gas, DATA / "GAS", normal_gases=(1, 2, 3, 4, 5))       # toluene novel
        prep_gas_drift(a.gas, DATA / "GAS_NH3", normal_gases=(1, 2, 4, 5, 6))   # ammonia novel
    if a.swat: prep_swat_official(*a.swat)
