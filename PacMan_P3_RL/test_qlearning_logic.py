#!/usr/bin/env python
"""
Test script to verify Q-learning implementation
"""

import sys
sys.path.insert(0, '/Users/dako/Documents/100-Academics/5100 AI_Fdn/PacMan_P3_RL')

from qlearningAgents import QLearningAgent
import util

print("Q-Learning Implementation Test")
print("=" * 50)

# Create a mock environment for testing
class MockEnvironment:
    def getLegalActions(self, state):
        if state == 'terminal':
            return []
        return ['north', 'south', 'east', 'west']

# Create Q-learning agent
agent = QLearningAgent(alpha=0.5, epsilon=0.1, gamma=0.9)

# Mock the getLegalActions method
agent.getLegalActions = lambda state: MockEnvironment().getLegalActions(state)

print("\n1. Testing getQValue for unseen state-action:")
q_val = agent.getQValue('state1', 'north')
print(f"   Q(state1, north) = {q_val} (should be 0.0)")
assert q_val == 0.0, "Failed: Should return 0.0 for unseen state-action"

print("\n2. Testing update method:")
print("   Updating: state1 --north--> state2, reward=10")
agent.update('state1', 'north', 'state2', 10)
q_val = agent.getQValue('state1', 'north')
print(f"   After update: Q(state1, north) = {q_val}")
print(f"   Expected: 10 * 0.5 = 5.0")
assert abs(q_val - 5.0) < 0.001, "Failed: Q-value update incorrect"

print("\n3. Testing computeValueFromQValues:")
# Set some Q-values manually
agent.qvalues[('state3', 'north')] = 5.0
agent.qvalues[('state3', 'south')] = 3.0
agent.qvalues[('state3', 'east')] = 7.0
agent.qvalues[('state3', 'west')] = 2.0

value = agent.computeValueFromQValues('state3')
print(f"   V(state3) = max Q-values = {value} (should be 7.0)")
assert value == 7.0, "Failed: Should return max Q-value"

print("\n4. Testing computeValueFromQValues for terminal state:")
value = agent.computeValueFromQValues('terminal')
print(f"   V(terminal) = {value} (should be 0.0)")
assert value == 0.0, "Failed: Terminal state should have value 0"

print("\n5. Testing computeActionFromQValues:")
best_action = agent.computeActionFromQValues('state3')
print(f"   Best action for state3: {best_action} (should be 'east')")
assert best_action == 'east', "Failed: Should return action with max Q-value"

print("\n6. Testing computeActionFromQValues for terminal state:")
action = agent.computeActionFromQValues('terminal')
print(f"   Action for terminal state: {action} (should be None)")
assert action is None, "Failed: Terminal state should return None"

print("\n7. Testing epsilon-greedy action selection:")
# Test that getAction sometimes explores
agent.epsilon = 0.5  # 50% exploration
actions_taken = []
for _ in range(100):
    action = agent.getAction('state3')
    actions_taken.append(action)

unique_actions = set(actions_taken)
print(f"   With epsilon=0.5, actions taken: {unique_actions}")
print(f"   Should include multiple different actions due to exploration")
assert len(unique_actions) > 1, "Failed: Should explore different actions"

print("\n8. Testing Q-learning update with discounting:")
agent.qvalues.clear()  # Reset Q-values
agent.qvalues[('state5', 'north')] = 10.0  # Next state has Q-value
agent.update('state4', 'south', 'state5', 5.0)
q_val = agent.getQValue('state4', 'south')
expected = 0.5 * (5.0 + 0.9 * 10.0)  # alpha * (reward + gamma * max_Q(s'))
print(f"   Q(state4, south) after update = {q_val}")
print(f"   Expected: 0.5 * (5 + 0.9 * 10) = {expected}")
assert abs(q_val - expected) < 0.001, "Failed: Discounting not working correctly"

print("\n✅ All tests passed! Q-learning implementation is correct.")
print("\nKey concepts verified:")
print("- Q-values initialized to 0 for unseen state-action pairs")
print("- Q-learning update rule with TD error")
print("- Value computation as max over Q-values")
print("- Epsilon-greedy exploration")
print("- Proper handling of terminal states")
