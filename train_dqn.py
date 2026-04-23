import gymnasium as gym
import ale_py
import numpy as np
import torch

from wrappers import PreprocessFrame, FrameStack, FrameSkip
from dqn_agent import DQNAgent

gym.register_envs(ale_py)


def train():
    env = gym.make("ALE/Pacman-v5", render_mode=None)
    env = FrameSkip(env, skip=4)
    env = PreprocessFrame(env)
    env = FrameStack(env, k=4)

    n_actions = env.action_space.n
    agent = DQNAgent(n_actions)

    episodes = 500

    rewards_history = []

    for episode in range(episodes):
        state, _ = env.reset()
        total_reward = 0
        done = False

        while not done:
            action = agent.select_action(state)

            next_state, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated

            # 🔥 REWARD SIMPLE Y EFECTIVO
            reward_shaped = np.sign(reward)

            agent.memory.push(state, action, reward_shaped, next_state, done)

            agent.train_step()

            state = next_state
            total_reward += reward

        rewards_history.append(total_reward)

        print(
            f"Episode {episode+1} | Reward: {total_reward:.2f} | "
            f"Epsilon: {agent.epsilon:.3f} | Memory: {len(agent.memory)}"
        )

        if (episode + 1) % 100 == 0:
            torch.save(agent.q_net.state_dict(), f"results/dqn_ep_{episode+1}.pth")

    env.close()
    torch.save(agent.q_net.state_dict(), "results/dqn_final.pth")

    np.save("results/rewards.npy", rewards_history)

    print("\n✅ Entrenamiento finalizado")
    print("📁 Modelo guardado en: results/dqn_final.pth")
    print("📊 Rewards guardados en: results/rewards.npy")

if __name__ == "__main__":
    train()