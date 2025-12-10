import streamlit as st
import numpy as np
import gymnasium as gym

# Load trained Q-table
Q = np.load("q_table.npy")

# Load Blackjack environment
env = gym.make("Blackjack-v1", sab=True)

def get_state_index(state):
    player_sum, dealer_card, usable_ace = state
    return player_sum, dealer_card, int(usable_ace)

def play_blackjack_with_ai():
    state, _ = env.reset()
    done = False
    steps = []

    while not done:
        p_sum, d_card, u_ace = get_state_index(state)
        action = np.argmax(Q[p_sum][d_card][u_ace])
        steps.append((state, action))

        state, reward, done, truncated, _ = env.step(action)

    outcome = "Win 🟩" if reward == 1 else "Loss 🟥" if reward == -1 else "Draw 🟨"
    return steps, outcome

# Streamlit UI
st.title("🧠 Blackjack AI Simulator 🎲")
st.markdown("This app uses a trained Q-Learning agent to play Blackjack automatically.")

if st.button("▶️ Play One Round with AI"):
    steps, outcome = play_blackjack_with_ai()

    st.subheader("Game Result:")
    st.success(outcome)

    st.subheader("Step-by-Step Decisions:")
    for i, (s, a) in enumerate(steps):
        st.write(f"Step {i+1}: State = {s}, Action = {'Stick' if a == 0 else 'Hit'}")
