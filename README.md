# 🟡 Pacman con Deep Reinforcement Learning (DQN)

Este proyecto implementa un agente capaz de aprender a jugar **Pacman (Atari)** utilizando **Deep Reinforcement Learning (DQN)** con PyTorch y Gymnasium.

El objetivo es comprender cómo un agente aprende a partir de imágenes, tomando decisiones que maximizan la recompensa acumulada.

---

# 🎮 1. Descripción del entorno

Se utiliza el entorno:

👉 ALE/Pacman-v5  
https://ale.farama.org/environments/pacman/

---

## 🧠 Observaciones del entorno

Pacman es un entorno complejo porque:

- El estado es una **imagen (no vector)**
- Hay múltiples objetivos simultáneos:
  - Comer pellets
  - Evadir fantasmas
  - Aprovechar power pellets
- Las recompensas son **escasas y retardadas**
- El entorno es altamente dinámico

👉 Esto hace que el aprendizaje sea significativamente más difícil que en entornos como LunarLander.

---

## 🧠 Estado (State)

Después del preprocesamiento:

(84,84,4)

Esto representa:

- 84x84 → imagen en escala de grises
- 4 → últimos 4 frames (Frame Stacking)

👉 Esto permite al agente inferir movimiento (velocidad y dirección).

---

## 🎮 Acciones (Actions)

Las acciones son discretas y dependen del entorno Atari:

| Acción | Descripción |
|------|-------------|
| 0 | No hacer nada |
| 1 | Arriba |
| 2 | Derecha |
| 3 | Izquierda |
| 4 | Abajo |

---

## 🎯 Recompensas (Rewards)

Las recompensas son definidas por el entorno:

| Evento | Recompensa |
|------|-----------|
| Comer pellet | positiva |
| Comer fantasma | alta positiva |
| Perder vida | negativa |
| Avanzar en el juego | pequeña positiva |

⚠️ Importante:

El agente **NO entiende el objetivo del juego**, solo aprende a maximizar la recompensa acumulada.

---

# 🔁 2. Flujo lógico del entrenamiento

El entrenamiento sigue este flujo:

---

## 🧩 Paso 1: Preprocesamiento

Se aplican wrappers:

- `FrameSkip` → reduce frecuencia de acciones
- `PreprocessFrame` → escala de grises + resize (84x84)
- `FrameStack` → combina 4 frames

👉 Esto reduce complejidad y captura movimiento.

---

## 🎮 Paso 2: Interacción agente-entorno

Por cada paso:

1. El agente observa el estado
2. Selecciona acción (ε-greedy)
3. Ejecuta acción
4. Recibe:
   - siguiente estado
   - recompensa
   - done

---

## 🧠 Paso 3: Experience Replay

Se guarda cada experiencia:
(state, action, reward, next_state, done)

Esto permite:

- romper correlación temporal
- mejorar estabilidad

---

## 🔄 Paso 4: Entrenamiento

Se toman muestras aleatorias del buffer y se calcula:
Q(s,a)

Se usa:

### ✅ Double DQN

- red principal → selecciona acción  
- red objetivo → evalúa acción  

👉 evita sobreestimación

---

## 🔁 Paso 5: Target Network

Cada cierto número de pasos:
target_net ← q_net

👉 estabiliza el aprendizaje

---

# 🧠 3. Red neuronal (CNN + Dueling)

Entrada: `(4, 84, 84)`

---

## 🔷 Capas convolucionales

- Conv2D (32, 8x8, stride 4)
- Conv2D (64, 4x4, stride 2)
- Conv2D (64, 3x3, stride 1)

👉 extrae características visuales

---

## 🔥 Dueling DQN

La red se divide en:

- Value Stream → valor del estado  
- Advantage Stream → ventaja de cada acción  

Combinación:
Q(s,a) = V(s) + (A(s,a) - mean(A))


👉 mejora aprendizaje en estados similares

---

# ⚙️ 4. Configuración del entrenamiento

| Parámetro | Valor |
|----------|------|
| Episodios | 500 |
| Batch size | 32 |
| Gamma | 0.99 |
| Replay Buffer | 50,000 |
| Epsilon inicial | 1.0 |
| Epsilon mínimo | 0.1 |
| Reward | sign(reward) |

---

## 🔥 Reward utilizado

Se usa:
reward = sign(reward)

Esto significa:

- positivo → +1  
- negativo → -1  
- neutro → 0  

👉 evita inestabilidad y simplifica el aprendizaje

---

# 📊 5. Resultados del entrenamiento

El agente muestra aprendizaje progresivo:

- Inicio: ~10–30
- Medio: mejora gradual
- Final:
  - promedio: 50–150
  - picos: **300+**

📈 Gráfica:

![Training](results/rewards_plot.png)

---

# 🎮 6. Comportamiento observado

El agente logra:

✔ Comer pellets consistentemente  
✔ Sobrevivir más tiempo  
✔ Evitar fantasmas ocasionalmente  

Sin embargo:

❌ No limpia el mapa completamente  
❌ No optimiza rutas  
❌ No desarrolla estrategia avanzada  

---

# 🧠 7. Reflexión de resultados

El agente **sí aprende**, pero con limitaciones claras.

Esto se debe a:

- DQN no modela planificación a largo plazo
- Pacman requiere estrategia compleja con muchos episodios más de aprendizaje
- recompensas son escasas

👉 Aun así, el aprendizaje emergente fue evidente.

---

# ⚠️ 8. ¿Qué fue lo más difícil?

Los principales retos fueron:

- Falta de capacidad de computo para entrenamiento apropiado 10.000 - 50.000 episodios
- Resultados muy bajos a pesar de la implementación de diferentes estrategias como Double DQN y Dueling.
- Al tratar de usar la extensión de google colab se tuvieron muchos inconvenientes.
- Diseñar un reward adecuado (se intentó con diferentes tipos de estrategias de reward pero al final la que mejor resultado arrojó fue esta última)
- Evitar colapso del entrenamiento
- Ajustar epsilon correctamente
- Estabilizar el aprendizaje

👉 pequeños cambios generaban grandes diferencias

---

# 🚀 9. Posibles mejoras

- PPO / A3C
- Curiosity-driven learning
- Reward shaping avanzado
- Más episodios (1000+)

---

# 📁 10. Estructura del proyecto

Pacman-DQN/
│
├── dqn_agent.py
├── dqn_cnn.py
├── train_dqn.py
├── wrappers.py
│
├── results/
│ ├── dqn_final.pth
│ ├── rewards.npy
│ ├── rewards_plot.png
│
├── play_pacman.py
├── plot_rewards.py
├── requirements.txt
└── README.md
---

# ▶️ 11. Cómo ejecutar

## Entrenamiento
python train_dqn.py

## Generar gráfica
python plot_rewards.py

## Ver agente jugando
python play_pacman.py


---

# 🧾 12. Conclusión

Este proyecto demuestra cómo aplicar Deep Reinforcement Learning a un entorno visual complejo.

Aunque el agente no alcanza comportamiento óptimo, logra:

- aprender de la experiencia  
- mejorar progresivamente  
- mostrar comportamientos emergentes  

👉 Cumple con los objetivos del proyecto y refleja las limitaciones reales del enfoque.

