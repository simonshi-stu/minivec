"""Measure the reference implementation to set hidden-test thresholds."""
import sys, time
import numpy as np
sys.path.insert(0, "reference")
from minivec.index import HNSWIndex, IVFPQIndex, FlatIndex
from minivec.bench import make_clustered, ground_truth, recall_at_k

def hnsw():
    n, d = 5000, 32
    data = make_clustered(n + 200, d, seed=1); base, q = data[:n], data[n:]
    gt = ground_truth(base, q, 10, "l2")
    for M, efc in ((16, 200), (16, 100), (8, 100)):
        idx = HNSWIndex(d, "l2", M=M, ef_construction=efc, seed=0)
        t = time.perf_counter(); idx.add(base, np.arange(n)); bt = time.perf_counter() - t
        for ef in (20, 50, 100):
            idx.reset_stats(); ids, _ = idx.search(q, 10, ef=ef)
            print(f"hnsw M={M} efc={efc} build={bt:.1f}s ef={ef} recall={recall_at_k(ids, gt):.4f} dc/n={idx.stats['distance_computations']/200/n:.3f}")
        if (M, efc) == (16, 200):
            rng = np.random.default_rng(0); gone = rng.choice(n, int(n*0.3), replace=False)
            idx.remove(gone); keep = np.setdiff1d(np.arange(n), gone)
            gt2 = keep[ground_truth(base[keep], q, 10, "l2")]
            ids, _ = idx.search(q, 10, ef=100)
            print(f"  after 30% delete recall={recall_at_k(ids, gt2):.4f} leaked={np.isin(ids, gone).sum()}")
            allowed = set(keep[::2].tolist()); sub = keep[::2]
            gt3 = sub[ground_truth(base[sub], q, 10, "l2")]
            ids, _ = idx.search(q, 10, ef=100, allowed=allowed)
            print(f"  filtered(50%) recall={recall_at_k(ids, gt3):.4f}")
    for metric in ("cosine", "ip"):
        idx = HNSWIndex(d, metric, seed=0); idx.add(base[:2000], np.arange(2000))
        g = ground_truth(base[:2000], q, 10, metric); ids, _ = idx.search(q, 10, ef=100)
        print(f"hnsw {metric} recall={recall_at_k(ids, g):.4f}")

def ivfpq():
    n, d = 8000, 32
    data = make_clustered(n + 200, d, seed=2); base, q = data[:n], data[n:]
    gt = ground_truth(base, q, 10, "l2")
    for m in (8, 16):
        idx = IVFPQIndex(d, "l2", nlist=64, m=m, nprobe=8, seed=0)
        t = time.perf_counter(); idx.train(base); idx.add(base, np.arange(n)); bt = time.perf_counter() - t
        for nprobe in (1, 8, 16):
            for rr in (0, 4):
                idx.reset_stats(); ids, _ = idx.search(q, 10, nprobe=nprobe, rerank=rr)
                print(f"ivfpq m={m} build={bt:.1f}s nprobe={nprobe} rerank={rr} recall={recall_at_k(ids, gt):.4f} dc/n={idx.stats['distance_computations']/200/n:.3f}")
        mb = idx.memory_bytes(); print("  mem", mb, "ratio codes/raw", mb["codes"]/mb["raw"])
    for seed in (3, 4):
        data = make_clustered(n + 200, d, seed=seed); base, q = data[:n], data[n:]
        gt = ground_truth(base, q, 10, "l2")
        idx = IVFPQIndex(d, "l2", nlist=64, m=8, nprobe=8, seed=seed); idx.train(base); idx.add(base, np.arange(n))
        a, _ = idx.search(q, 10); b, _ = idx.search(q, 10, rerank=4)
        print(f"ivfpq seed={seed} recall={recall_at_k(a, gt):.4f} rerank4={recall_at_k(b, gt):.4f}")

{"hnsw": hnsw, "ivfpq": ivfpq}[sys.argv[1]]()
