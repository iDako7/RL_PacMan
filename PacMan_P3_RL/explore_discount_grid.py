#!/usr/bin/env python
"""
Helper script to explore DiscountGrid and find optimal parameters for Question 2
"""

import sys
sys.path.insert(0, '/Users/dako/Documents/100-Academics/5100 AI_Fdn/PacMan_P3_RL')

from gridworld import Gridworld, GridworldEnvironment, getUserAction, runEpisode
from valueIterationAgents import ValueIterationAgent
import textGridworldDisplay

# Let's first understand the DiscountGrid layout
print("DiscountGrid Layout Analysis")
print("=" * 50)
print("""
The DiscountGrid has:
- Start state: Bottom left (yellow square)
- Close exit: +1 (middle row, closer to start)
- Distant exit: +10 (middle row, farther from start)
- Cliff: -10 (entire bottom row except start - the red states)

Grid structure (approximate):
    [    ] [    ] [    ] [ +10]
    [    ] [    ] [ +1 ] [    ]
    [ S  ] [ -10] [ -10] [ -10]

Key paths:
- RED path (risky): Goes along bottom near cliff to reach exits
- GREEN path (safe): Goes along top to avoid cliff
""")

# Test different parameter combinations
def test_parameters(discount, noise, living_reward, description=""):
    """Test a specific parameter combination and show the policy"""
    import gridworld
    import util
    
    grid = gridworld.getDiscountGrid()
    mdp = Gridworld(grid)
    
    # Run value iteration with these parameters
    mdp.setNoise(noise)
    mdp.setLivingReward(living_reward)
    agent = ValueIterationAgent(mdp, discount=discount, iterations=100)
    
    print(f"\n{description}")
    print(f"Parameters: discount={discount}, noise={noise}, living_reward={living_reward}")
    print("Policy visualization (simplified):")
    
    # Key states to check for policy
    key_states = [
        (0, 0),  # Start position
        (0, 1),  # One up from start
        (1, 0),  # One right from start (cliff)
        (1, 1),  # Diagonal from start
        (2, 1),  # Near close exit
        (3, 1),  # Near distant exit
    ]
    
    for state in key_states:
        if state in mdp.getStates() and not mdp.isTerminal(state):
            policy = agent.getPolicy(state)
            value = agent.getValue(state)
            print(f"  State {state}: {policy} (V={value:.2f})")
    
    return agent

# Now let's find parameters for each requirement
print("\n" + "=" * 50)
print("FINDING OPTIMAL PARAMETERS FOR EACH POLICY")
print("=" * 50)

# Question 2a: Prefer close exit (+1), risking cliff
print("\n2a: Close exit, risk cliff")
print("Strategy: Low discount (prefer immediate), low/no noise (deterministic), small negative living reward")
test_parameters(0.1, 0.0, 0.0, "Testing for 2a")

# Question 2b: Prefer close exit (+1), avoiding cliff  
print("\n2b: Close exit, avoid cliff")
print("Strategy: Low discount, HIGH noise (avoid risky paths), small negative living reward")
test_parameters(0.3, 0.3, 0.0, "Testing for 2b")

# Question 2c: Prefer distant exit (+10), risking cliff
print("\n2c: Distant exit (+10), risk cliff")
print("Strategy: High discount (value future +10), low noise, small negative living reward")
test_parameters(0.9, 0.0, 0.0, "Testing for 2c")

# Question 2d: Prefer distant exit (+10), avoiding cliff
print("\n2d: Distant exit (+10), avoid cliff")
print("Strategy: High discount, HIGH noise (safe path to +10), small negative living reward")
test_parameters(0.9, 0.3, 0.0, "Testing for 2d")

# Question 2e: Never terminate (avoid all exits and cliff)
print("\n2e: Never terminate")
print("Strategy: Any discount, low/no noise, POSITIVE living reward (incentive to keep living)")
test_parameters(0.9, 0.0, 1.0, "Testing for 2e")

print("\n" + "=" * 50)
print("Use these insights to set parameters in analysis.py")
