import numpy as np
import random

# Tamaño del laberinto
grid_size = 6
n_states = grid_size * grid_size
n_actions = 4  # 0=arriba, 1=abajo, 2=izquierda, 3=derecha

# Parámetros
alpha = 0.1
gamma = 0.9
epsilon = 0.2
episodes = 1000

# Inicio y meta
start_state = 0
goal_state = 35

# Obstáculos
obstacles = [3, 7, 9, 13, 17, 21, 24, 26, 34]

Q = np.zeros((n_states, n_actions))

def state_to_pos(state):
    return state // grid_size, state % grid_size

def pos_to_state(r, c):
    return r * grid_size + c

def get_next_state(state, action):
    r, c = state_to_pos(state)

    if action == 0 and r > 0:
        r -= 1
    elif action == 1 and r < grid_size - 1:
        r += 1
    elif action == 2 and c > 0:
        c -= 1
    elif action == 3 and c < grid_size - 1:
        c += 1

    next_state = pos_to_state(r, c)

    if next_state in obstacles:
        return state

    return next_state

def reward(state):
    if state == goal_state:
        return 100
    return -1

# Entrenamiento
for episode in range(episodes):
    state = start_state

    while state != goal_state:

        if random.random() < epsilon:
            action = random.randint(0, 3)
        else:
            action = np.argmax(Q[state])

        next_state = get_next_state(state, action)
        r = reward(next_state)

        Q[state, action] = Q[state, action] + alpha * (
            r + gamma * np.max(Q[next_state]) - Q[state, action]
        )

        state = next_state

print("Entrenamiento finalizado.")

# Mostrar la ruta aprendida
print("\nRuta encontrada:")

state = start_state
ruta = [state]

while state != goal_state:
    action = np.argmax(Q[state])
    next_state = get_next_state(state, action)

    if next_state == state:
        break

    ruta.append(next_state)
    state = next_state

print(ruta)