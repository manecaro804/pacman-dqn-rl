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

    for episode in range(episodes):
        state, _ = env.reset()
        total_reward = 0
        done = False

        prev_action = None
        same_action_count = 0

        while not done:
            action = agent.select_action(state)

            # 🔥 tracking de acciones repetidas
            if action == prev_action:
                same_action_count += 1
            else:
                same_action_count = 0

            prev_action = action

            next_state, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated

            # =========================================
            # 🔥 REWARD SHAPING AVANZADO
            # =========================================

            reward_shaped = 0

            # 🟡 Comer pellet
            if reward > 0:
                reward_shaped += 10

            # 👻 BONUS por comer fantasma (reward alto en Pacman)
            if reward >= 200:
                reward_shaped += 20

            # 🧠 BONUS por buen comportamiento (reward medio-alto)
            if reward > 50:
                reward_shaped += 5

            # 🔴 Morir
            if done:
                reward_shaped -= 100

            # 🔵 Supervivencia leve
            reward_shaped += 0.05

            # ⚠️ Penalizar falta de progreso (más suave)
            if reward == 0:
                reward_shaped -= 0.05

            # 🚫 Penalizar quedarse haciendo lo mismo
            if same_action_count > 10:
                reward_shaped -= 0.2

            # 🔥 pequeño incentivo a moverse
            reward_shaped += 0.02

            # CLIPPING FINAL
            reward_shaped = np.clip(reward_shaped, -1, 1)

            # Guardar experiencia
            agent.memory.push(state, action, reward_shaped, next_state, done)

            # 🔥 step_count SIEMPRE incrementa
            agent.step_count += 1

            # Entrenamiento
            if agent.step_count % 4 == 0:
                agent.train_step()

            state = next_state
            total_reward += reward

        print(
            f"Episode {episode+1} | Reward: {total_reward:.2f} | "
            f"Epsilon: {agent.epsilon:.3f} | Memory: {len(agent.memory)}"
        )

        # 💾 checkpoint
        if (episode + 1) % 100 == 0:
            torch.save(agent.q_net.state_dict(), f"results/dqn_ep_{episode+1}.pth")
            print(f"💾 Checkpoint guardado en episode {episode+1}")

    env.close()

    # 💾 modelo final
    torch.save(agent.q_net.state_dict(), "results/dqn_pacman_final.pth")
    print("\n✅ Modelo final guardado en results/dqn_pacman_final.pth")


if __name__ == "__main__":
    train()