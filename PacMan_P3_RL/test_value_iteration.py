import sys
import os
import traceback

# Add the directory to the path
sys.path.insert(0, '/Users/dako/Documents/100-Academics/5100 AI_Fdn/PacMan_P3_RL')

try:
    # Import necessary modules
    from gridworld import Gridworld, makeGrid, getUserAction, runEpisode
    from valueIterationAgents import ValueIterationAgent
    import textGridworldDisplay
    
    # Create a simple grid
    grid_str = """
    _  _  1
    _  #  _
    S  _  _
    """
    
    # Parse the grid
    grid = makeGrid(grid_str.strip().split('\n'))
    mdp = Gridworld(grid)
    
    # Create Value Iteration Agent
    vi_agent = ValueIterationAgent(mdp, discount=0.9, iterations=5)
    
    # Test the methods
    print("Value Iteration Test Results")
    print("=" * 40)
    print(f"Start State: {mdp.getStartState()}")
    print(f"States: {mdp.getStates()}")
    print()
    
    # Check values for a few states
    for state in [(0, 0), (0, 1), (0, 2), (2, 0), (2, 2)]:
        if state in mdp.getStates():
            value = vi_agent.getValue(state)
            policy = vi_agent.getPolicy(state)
            print(f"State {state}: Value={value:.3f}, Policy={policy}")
    
    print()
    print("Testing Q-Value computation:")
    state = (0, 0)
    if state in mdp.getStates():
        actions = mdp.getPossibleActions(state)
        for action in actions:
            qvalue = vi_agent.getQValue(state, action)
            print(f"  Q({state}, {action}) = {qvalue:.3f}")
    
    print("\nAll methods implemented successfully!")
    
except Exception as e:
    print(f"Error occurred: {e}")
    traceback.print_exc()
