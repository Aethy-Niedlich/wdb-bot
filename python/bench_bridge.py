import time
import numpy as np
from wdb.node_env import NodeWorkerPool, NodeVecEnv, WorkerConfig

def bench(W, K, steps):
    print(f"Benchmarking W={W} K={K} (Total {W*K} envs)...")
    pool = NodeWorkerPool(W=W, cfg=WorkerConfig(K=K, vocab=list(range(32)), cwd=".")).start()
    venv = NodeVecEnv(pool, obs_dim=pool.workers[0].obs_dim)
    
    descs = [{"kind": "round_start", "ego_team": 2}] * (W * K)
    venv.reset(descs)
    
    # Warmup
    for _ in range(10):
        venv.step(np.zeros(W * K, dtype=np.int32))
        
    t0 = time.time()
    for _ in range(steps):
        venv.step(np.zeros(W * K, dtype=np.int32))
    t1 = time.time()
    pool.close()
    
    total_steps = steps * W * K
    total_time = t1 - t0
    steps_per_sec = total_steps / total_time
    print(f"  Total steps: {total_steps}")
    print(f"  Wall time: {total_time:.4f}s")
    print(f"  Aggregate steps/s: {steps_per_sec:.0f}")
    # Assuming 2 cores on the codespace, per-core efficiency:
    print(f"  Steps/s per core (@2 cores): {steps_per_sec / 2:.0f}")

if __name__ == "__main__":
    bench(W=1, K=32, steps=1000)
    bench(W=2, K=32, steps=1000)