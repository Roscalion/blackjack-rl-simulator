import gymnasium as gym
import numpy as np

# Load the trained Q-table
Q = np.load("q_table.npy")

# Initialize Blackjack environment
env = gym.make("Blackjack-v1", sab=True)

# Track results
wins, losses, draws = 0, 0, 0
episodes = 10000  # keep it small for space & speed

def get_state_index(state):
    player_sum, dealer_card, usable_ace = state
    return player_sum, dealer_card, int(usable_ace)

# Run agent evaluation
for _ in range(episodes):
    state, _ = env.reset()
    done = False

    while not done:
        p_sum, d_card, u_ace = get_state_index(state)
        action = np.argmax(Q[p_sum][d_card][u_ace])  # always choose best known action
        state, reward, done, truncated, _ = env.step(action)

    # Track result
    if reward == 1:
        wins += 1
    elif reward == -1:
        losses += 1
    else:
        draws += 1

# Final results
print("\n🎯 Agent Performance After Training:")
print(f"🟩 Wins:   {wins} ({wins/episodes:.2%})")
print(f"🟥 Losses: {losses} ({losses/episodes:.2%})")
print(f"🟨 Draws:  {draws} ({draws/episodes:.2%})")
