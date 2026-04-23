import numpy as np
import matplotlib.pyplot as plt

# 🔥 cargar rewards automáticamente
rewards = np.load("results/rewards.npy")

# 🔥 media móvil (suavizado)
def moving_average(data, window_size=20):
    return np.convolve(data, np.ones(window_size)/window_size, mode='valid')

smoothed = moving_average(rewards)

plt.figure(figsize=(12,6))

plt.plot(rewards, alpha=0.3, label="Reward por episodio")
plt.plot(range(len(smoothed)), smoothed, linewidth=2, label="Media móvil (20)")

plt.title("Entrenamiento DQN en Pacman")
plt.xlabel("Episodios")
plt.ylabel("Reward")
plt.legend()
plt.grid()

plt.savefig("results/rewards_plot.png")
plt.show()