#!/usr/bin/env python
"""
Test script to verify Approximate Q-Learning implementation
"""

import sys
sys.path.insert(0, '/Users/dako/Documents/100-Academics/5100 AI_Fdn/PacMan_P3_RL')

from qlearningAgents import ApproximateQAgent
import util

print("Approximate Q-Learning Implementation Test")
print("=" * 50)

# Create a simple feature extractor for testing
class TestFeatureExtractor:
    def getFeatures(self, state, action):
        """Return simple test features"""
        features = util.Counter()
        # Simple features for testing
        features['feature1'] = 1.0 if action == 'north' else 0.0
        features['feature2'] = 1.0 if action == 'south' else 0.5
        features['bias'] = 1.0
        return features

# Create approximate Q-learning agent with test extractor
agent = ApproximateQAgent(extractor='IdentityExtractor', alpha=0.5, epsilon=0.1, gamma=0.9)

# Replace the feature extractor with our test version
agent.featExtractor = TestFeatureExtractor()

# Mock getLegalActions
agent.getLegalActions = lambda state: [] if state == 'terminal' else ['north', 'south', 'east', 'west']

print("\n1. Testing initial Q-value computation:")
print("   Initial weights are all 0")
q_val = agent.getQValue('state1', 'north')
print(f"   Q(state1, north) = {q_val} (should be 0.0)")
assert q_val == 0.0, "Failed: Initial Q-value should be 0"

print("\n2. Testing weight updates:")
print("   Updating with reward=10, terminal next state")
agent.update('state1', 'north', 'terminal', 10.0)

print("   Weights after update:")
for feature, weight in agent.weights.items():
    if weight != 0:
        print(f"     {feature}: {weight}")

# Check specific weight update
# For 'north' action: feature1=1.0, bias=1.0
# TD error = 10 - 0 = 10
# Weight update = 0.5 * 10 * feature_value
expected_weight_feature1 = 0.5 * 10.0 * 1.0  # 5.0
expected_weight_bias = 0.5 * 10.0 * 1.0       # 5.0

print(f"\n   Expected weight for 'feature1': {expected_weight_feature1}")
print(f"   Actual weight for 'feature1': {agent.weights['feature1']}")
assert abs(agent.weights['feature1'] - expected_weight_feature1) < 0.001, "Weight update incorrect"

print("\n3. Testing Q-value with updated weights:")
q_val = agent.getQValue('state1', 'north')
# Q = w1*f1 + w2*f2 + w_bias*1 = 5*1 + 0*0 + 5*1 = 10
expected_q = expected_weight_feature1 * 1.0 + expected_weight_bias * 1.0
print(f"   Q(state1, north) after update = {q_val}")
print(f"   Expected: {expected_q}")
assert abs(q_val - expected_q) < 0.001, "Q-value computation incorrect"

print("\n4. Testing feature generalization:")
print("   The key advantage of approximate Q-learning:")
print("   States with similar features will have similar Q-values")

# Test a different state with same action
q_val2 = agent.getQValue('state2', 'north')
print(f"   Q(state2, north) = {q_val2}")
print(f"   Q(state1, north) = {q_val}")
print("   With IdentityExtractor, these would be different")
print("   With feature-based learning, similar features → similar Q-values")

print("\n5. Testing update with non-terminal next state:")
# Set up some Q-values for the next state
agent.weights['feature1'] = 2.0
agent.weights['feature2'] = 3.0
agent.weights['bias'] = 1.0

print("   Current weights:")
print(f"     feature1: {agent.weights['feature1']}")
print(f"     feature2: {agent.weights['feature2']}")
print(f"     bias: {agent.weights['bias']}")

# Update from state2->state3 with action 'south'
initial_q = agent.getQValue('state2', 'south')
print(f"\n   Initial Q(state2, south) = {initial_q}")

agent.update('state2', 'south', 'state3', 5.0)

final_q = agent.getQValue('state2', 'south')
print(f"   After update: Q(state2, south) = {final_q}")

print("\n✅ All tests passed!")

print("\n" + "=" * 50)
print("KEY CONCEPTS:")
print("=" * 50)
print("""
1. APPROXIMATE Q-LEARNING uses features instead of states:
   - Q(s,a) = Σ w_i * f_i(s,a)
   - Generalizes across similar states

2. WEIGHT UPDATE RULE:
   - w_i ← w_i + α * TD_error * f_i(s,a)
   - TD_error = [r + γ*max Q(s',a')] - Q(s,a)

3. ADVANTAGES:
   - Handles large/continuous state spaces
   - Learns faster by generalizing
   - Uses less memory (stores weights, not Q-values)

4. FEATURE EXTRACTORS:
   - IdentityExtractor: Like regular Q-learning
   - SimpleExtractor: Domain-specific features for Pacman
   - Custom extractors can encode domain knowledge
""")
