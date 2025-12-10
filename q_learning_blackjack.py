import gymnasium as gym
import numpy as np
import matplotlib.pyplot as plt

# Create the Blackjack environment
env = gym.make("Blackjack-v1", sab=True)

# Q-table dimensions:
# player_sum (0–31), dealer_card (1–10), usable_ace (0/1), action (hit/stick)
Q = np.zeros((32, 11, 2, 2))

# Learning hyperparameters
alpha = 0.1        # learning rate
gamma = 0.9        # discount factor
epsilon = 1.0      # exploration rate
epsilon_decay = 0.9995
epsilon_min = 0.05

episodes = 100000
rewards_over_time = []

# Convert environment state into index positions
def get_state_index(state):
    player_sum, dealer_card, usable_ace = state
    return player_sum, dealer_card, int(usable_ace)

print("Training Blackjack AI agent...")

# Q-Learning training loop
for episode in range(episodes):
    state, _ = env.reset()
    done = False
    episode_reward = 0

    while not done:
        p_sum, d_card, u_ace = get_state_index(state)

        # Epsilon-greedy action selection
        if np.random.random() < epsilon:
            action = env.action_space.sample()
        else:
            action = np.argmax(Q[p_sum][d_card][u_ace])

        next_state, reward, done, truncated, _ = env.step(action)
        np_sum, nd_card, nu_ace = get_state_index(next_state)

        # Q-learning update rule
        best_next_action = np.argmax(Q[np_sum][nd_card][nu_ace])
        td_target = reward + gamma * Q[np_sum][nd_card][nu_ace][best_next_action]
        td_error = td_target - Q[p_sum][d_card][u_ace][action]

        Q[p_sum][d_card][u_ace][action] += alpha * td_error

        state = next_state
        episode_reward += reward

    # Decay epsilon
    if epsilon > epsilon_min:
        epsilon *= epsilon_decay

    # Track progress every 1000 episodes
    if episode % 1000 == 0:
        rewards_over_time.append(episode_reward)

    # Print updates every 20k episodes
    if episode % 20000 == 0:
        print(f"Episode {episode}, Exploration (epsilon): {epsilon:.3f}")

print("Training complete!")

# Save learned Q-table
np.save("q_table.npy", Q)
print("Saved Q-table as q_table.npy")

# Plot learning curve
plt.figure(figsize=(10,5))
plt.plot(rewards_over_time)
plt.title("Blackjack RL Agent Training Progress")
plt.xlabel("Episode (x1000)")
plt.ylabel("Reward")
plt.grid(True)
plt.show()
