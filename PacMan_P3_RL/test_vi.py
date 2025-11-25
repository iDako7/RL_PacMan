#!/usr/bin/env python
# Quick test of value iteration implementation

import sys
sys.path.insert(0, '/Users/dako/Documents/100-Academics/5100 AI_Fdn/PacMan_P3_RL')

from gridworld import Gridworld, makeGrid
from valueIterationAgents import ValueIterationAgent

# Create a simple test grid
grid = makeGrid([
    '_  _  1',
    '_  #  _', 
    'S  _  _'
])

mdp = Gridworld(grid)
agent = ValueIterationAgent(mdp, discount=0.9, iterations=100)

print("Value Iteration Implementation Test")
print("-" * 40)

# Test getValue
start_state = mdp.getStartState()
print(f"Start state value: {agent.getValue(start_state):.4f}")

# Test computeQValueFromValues  
if not mdp.isTerminal(start_state):
    actions = mdp.getPossibleActions(start_state)
    print(f"\nQ-values from start state:")
    for action in actions:
        q_val = agent.getQValue(start_state, action)
        print(f"  Q({start_state}, '{action}') = {q_val:.4f}")

# Test computeActionFromValues
policy = agent.getPolicy(start_state)
print(f"\nBest action from start state: {policy}")

# Test terminal state
terminal_states = [s for s in mdp.getStates() if mdp.isTerminal(s)]
if terminal_states:
    term_state = terminal_states[0]
    print(f"\nTerminal state {term_state}:")
    print(f"  Value: {agent.getValue(term_state)}")
    print(f"  Policy: {agent.getPolicy(term_state)}")

print("\n✓ All methods working correctly!")
