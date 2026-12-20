"""G8 helper (CPU/disk only): pack the LUNA25 and NLST nodule blocks (64x128x128 int16 each, one file per lesion on the HDD root
disk) into one contiguous array per set, so that the LUNA25-baseline loader reads one 2 MB row per lesion instead of page-faulting
an mmap of a scattered small file (benchmark 20/12: 0.33 s per lesion from the single files). The values are copied unchanged.
Writes revision_EURA/out/cache/{luna25,nlst}_blocks.npy and _meta.npz (origin, spacing, transform; row order = luna25_meta.npz aid /
feats/nlst_meta.csv aid). Resumable via a progress file; never touches the source files.
    nice -n 19 ionice -c3 python -I src/rev_g8_pack.py luna25|nlst
"""
import os, sys, time
import numpy as np, pandas as pd

H = os.path.expanduser("~/paper_fm"); OUT = f"{H}/revision_EURA"; C = f"{OUT}/out/cache"
sys.path.insert(0, f"{OUT}/src")
import rev_memwatch  # noqa: E402
SRC = {"luna25": os.path.expanduser("~/paper_pathology/data/luna25/luna25_nodule_blocks"), "nlst": os.path.expanduser("~/nlst/blocks")}


def ids(name):
    if name == "luna25": return np.load(os.path.expanduser("~/paper_pathology/exp/luna25_meta.npz"), allow_pickle=True)["aid"]
    return pd.read_csv(f"{H}/feats/nlst_meta.csv").aid.values


def main(name):
    rev_memwatch.start(); os.makedirs(C, exist_ok=True)
    out, meta, prog = f"{C}/{name}_blocks.npy", f"{C}/{name}_meta.npz", f"{C}/{name}_blocks.progress"
    if os.path.exists(meta): print("exists", meta); return
    A = ids(name); N = len(A); src = SRC[name]
    X = np.lib.format.open_memmap(out, mode="r+" if os.path.exists(out) else "w+", dtype=np.int16, shape=(N, 64, 128, 128))
    start = int(open(prog).read()) if os.path.exists(prog) else 0; t0 = time.time()
    for i in range(start, N):
        b = np.load(f"{src}/image/{A[i]}.npy"); assert b.shape == (64, 128, 128) and b.dtype == np.int16, (A[i], b.shape, b.dtype)
        X[i] = b
        if (i + 1) % 250 == 0:
            X.flush(); open(prog, "w").write(str(i + 1)); print(f"{name} {i + 1}/{N} {time.time() - t0:.0f}s", flush=True)
    X.flush(); del X
    org, sp, tm = [], [], []
    for a in A:
        md = np.load(f"{src}/metadata/{a}.npy", allow_pickle=True).item()
        org.append(md["origin"]); sp.append(md["spacing"])
        tm.append(md["transform"] if "transform" in md else np.asarray(md["direction"]).reshape(3, 3))
    np.savez(meta, aid=A, origin=np.array(org), spacing=np.array(sp), transform=np.array(tm))
    Y = np.load(out, mmap_mode="r")  # spot check
    for i in np.random.RandomState(0).choice(N, 20, replace=False): assert np.array_equal(Y[i], np.load(f"{src}/image/{A[i]}.npy"))
    print(f"packed {name}: {N} blocks in {time.time() - t0:.0f}s; spot check of 20 rows OK", flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
