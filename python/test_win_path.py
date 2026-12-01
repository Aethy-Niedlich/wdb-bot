import numpy as np
from wdb.node_env import NodeWorkerPool, NodeVecEnv, WorkerConfig

def test_forced_win():
    print("--- Testing Forced Win (+100) ---")
    pool = NodeWorkerPool(W=1, cfg=WorkerConfig(K=1, vocab=list(range(32)), cwd=".")).start()
    venv = NodeVecEnv(pool, obs_dim=pool.workers[0].obs_dim)

    # Force win for team 2, ego is team 2
    descs = [{"kind": "round_start", "ego_team": 2, "_debug_force_goal": True, "_debug_force_win_team": 2}]
    venv.reset(descs)

    for _ in range(5):
        actions = np.array([0])
        obs, rew, term, trunc, infos = venv.step(actions)
        if len(infos["ledger"]) > 0:
            row = infos["ledger"][0]
            print("DEBUG ROW:", row)
            assert row["reason"] == "goal", "Expected goal"
            assert row["outcome"] == "win", "Expected win"
            assert row["reward"] == 100.0, f"Expected +100, got {row['reward']}"
            print("SUCCESS: Forced win path verified! +100 fired.")
            break
    else:
        print("FAILED: Did not reach a goal state.")
    pool.close()

def test_random_winrate(episodes=200):
    print(f"\n--- Testing Random Win Rate ({episodes} episodes) ---")
    K = 32
    pool = NodeWorkerPool(W=1, cfg=WorkerConfig(K=K, vocab=list(range(32)), cwd=".")).start()
    venv = NodeVecEnv(pool, obs_dim=pool.workers[0].obs_dim)

    wins = 0
    losses = 0
    total_eps = 0
    
    while total_eps < episodes:
        descs = []
        for i in range(K):
            ego_team = 2 if i % 2 == 0 else 3
            # Randomly assign the winning team to get true 50% sample
            win_team = 2 if np.random.rand() < 0.5 else 3
            descs.append({
                "kind": "round_start", 
                "seed": int(np.random.randint(0, 100000)), # Fresh seed to avoid cache
                "ego_team": ego_team, 
                "_debug_force_goal": True, 
                "_debug_force_win_team": win_team
            })
        venv.reset(descs)
        
        # 1 step is enough to finish the forced goals
        actions = np.random.randint(0, 32, size=K)
        obs, rew, term, trunc, infos = venv.step(actions)
        
        for row in infos["ledger"]:
            total_eps += 1
            if row["outcome"] == "win":
                wins += 1
            elif row["outcome"] == "loss":
                losses += 1
                
    print(f"Total episodes: {total_eps}")
    print(f"Wins: {wins}, Losses: {losses}")
    print(f"Win Rate: {wins / total_eps * 100:.1f}%")
    pool.close()

if __name__ == "__main__":
    test_forced_win()
    test_random_winrate()