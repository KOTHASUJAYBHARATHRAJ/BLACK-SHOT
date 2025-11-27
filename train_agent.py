import numpy as np
from dqn_agent import DQNAgent
from game_env import GameEnv
import random

class MockEnv(GameEnv):
    def update_targets(self, _):
        # Simulate a target moving around
        tx = random.randint(100, 500)
        ty = random.randint(100, 400)
        w, h = 100, 200
        hx1, hx2 = tx + 20, tx + 80
        hy1, hy2 = ty, ty + 60
        
        self.targets = [{
            'box': (tx, ty, w, h),
            'head_zone': (hx1, hy1, hx2, hy2),
            'type': 'HOSTILE'
        }]

print("🧠 PRE-TRAINING AGENT...")
env = MockEnv()
agent = DQNAgent(state_size=6, action_size=6, load_model=False)

episodes = 200
batch_size = 64

for e in range(episodes):
    state = env.reset()
    env.update_targets([]) 
    total_reward = 0
    
    for time in range(300):
        action = agent.act(state)
        next_state, reward, done, _ = env.step(action)
        
        # Move target slightly
        if env.targets:
            t = env.targets[0]
            move_x = random.randint(-2, 2)
            t['box'] = (t['box'][0]+move_x, t['box'][1], t['box'][2], t['box'][3])
            t['head_zone'] = (t['head_zone'][0]+move_x, t['head_zone'][1], t['head_zone'][2], t['head_zone'][3])
        
        agent.remember(state, action, reward, next_state, done)
        state = next_state
        total_reward += reward
        if done: break
        if len(agent.memory) > batch_size: agent.replay(batch_size)

    print(f"Episode: {e+1}/{episodes} | Score: {env.score} | Reward: {total_reward:.2f}")

agent.save('trained_model.pth')
print("✅ TRAINING COMPLETE.")