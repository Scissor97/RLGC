import numpy as np

action_map = {
    0:[0,0,0], 1:[0,0,1], 2:[0,0,-1],
    3:[0,1,0], 4:[0,1,1], 5:[0,1,-1],
    6:[0,-1,0], 7:[0,-1,1], 8:[0,-1,-1],
    9:[1,0,0], 10:[1,0,1], 11:[1,0,-1],
    12:[1,1,0], 13:[1,1,1], 14:[1,1,-1],
    15:[1,-1,0], 16:[1,-1,1], 17:[1,-1,-1],
    18:[-1,0,0], 19:[-1,0,1], 20:[-1,0,-1],
    21:[-1,1,0], 22:[-1,1,1], 23:[-1,1,-1],
    24:[-1,-1,0], 25:[-1,-1,1], 26:[-1,-1,-1]
}

class State():
    def __init__(self, size, move_range):
        self.state = np.zeros(size, dtype=np.float32)
        self.move_range = float(move_range)
        self.image = np.zeros(size, dtype=np.float32)

    def reset(self, x):
        self.image = x.astype(np.float32)
        self.state = np.clip(self.image / 255., a_min=0., a_max=1.)

    def step(self, act):
        move_map = np.zeros_like(self.image, dtype=np.float32)

        for i in range(1, len(action_map)):   # 包含 1~26，跳过 0(no-op)
            delta = np.array(action_map[i], dtype=np.float32).reshape(1, 3, 1, 1)
            flag = (act == i).astype(np.float32)[:, np.newaxis, :, :]
            move = delta * flag

            self.image = np.clip(self.image + move, a_min=0., a_max=255.)
            move_map += move

        self.state = self.image / 255.
        return move_map