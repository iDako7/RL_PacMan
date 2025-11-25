# search.py
# ---------
# Licensing Information:  You are free to use or extend these projects for
# educational purposes provided that (1) you do not distribute or publish
# solutions, (2) you retain this notice, and (3) you provide clear
# attribution to UC Berkeley, including a link to http://ai.berkeley.edu.
# 
# Attribution Information: The Pacman AI projects were developed at UC Berkeley.
# The core projects and autograders were primarily created by John DeNero
# (denero@cs.berkeley.edu) and Dan Klein (klein@cs.berkeley.edu).
# Student side autograding was added by Brad Miller, Nick Hay, and
# Pieter Abbeel (pabbeel@cs.berkeley.edu).


"""
In search.py, you will implement generic search algorithms which are called by
Pacman agents (in searchAgents.py).
"""

import util

class SearchProblem:
    """
    This class outlines the structure of a search problem, but doesn't implement
    any of the methods (in object-oriented terminology: an abstract class).

    You do not need to change anything in this class, ever.
    """

    def getStartState(self):
        """
        Returns the start state for the search problem.
        """
        util.raiseNotDefined()

    def isGoalState(self, state):
        """
          state: Search state

        Returns True if and only if the state is a valid goal state.
        """
        util.raiseNotDefined()

    def getSuccessors(self, state):
        """
          state: Search state

        For a given state, this should return a list of triples, (successor,
        action, stepCost), where 'successor' is a successor to the current
        state, 'action' is the action required to get there, and 'stepCost' is
        the incremental cost of expanding to that successor.
        """
        util.raiseNotDefined()

    def getCostOfActions(self, actions):
        """
         actions: A list of actions to take

        This method returns the total cost of a particular sequence of actions.
        The sequence must be composed of legal moves.
        """
        util.raiseNotDefined()


def tinyMazeSearch(problem):
    """
    Returns a sequence of moves that solves tinyMaze.  For any other maze, the
    sequence of moves will be incorrect, so only use this for tinyMaze.
    """
    from game import Directions
    s = Directions.SOUTH
    w = Directions.WEST
    return  [s, s, w, s, w, w, s, w]

def depthFirstSearch(problem: SearchProblem):
    """
    Search the deepest nodes in the search tree first.
    """
    stack = [(problem.getStartState(), [])]  # (state, path_to_state)
    visited = set()
    
    while stack:
        current_state, path = stack.pop()
        
        if problem.isGoalState(current_state):
            return path
            
        if current_state not in visited:
            visited.add(current_state)
            
            # Explore all successors and add them to the stack
            successors = problem.getSuccessors(current_state)
            for successor_state, action, cost in successors:
                if successor_state not in visited:
                    new_path = path + [action]
                    stack.append((successor_state, new_path))
    
    return []  # No solution found

def breadthFirstSearch(problem: SearchProblem):
    """Search the shallowest nodes in the search tree first."""
    "*** YOUR CODE HERE ***"
    from collections import deque
    queue = deque()
    queue.append((problem.getStartState(),[]))
    visited = set()

    while queue:
        current, path = queue.popleft()

        if problem.isGoalState(current):
            return path
        
        if current not in visited:
            visited.add(current)

            successors = problem.getSuccessors(current)
            for successor_state, action, cost in successors:
                if successor_state not in visited:
                    new_path = path + [action]
                    queue.append((successor_state, new_path))
    
    return []  # No solution found

def uniformCostSearch(problem: SearchProblem):
    """Search the node of least total cost first."""
    "*** YOUR CODE HERE ***"
    
    pq = util.PriorityQueue()
    pq.push((problem.getStartState(), []), 0)  # (state, path), priority
    visited = set()
        
    while not pq.isEmpty():
        current_state, path = pq.pop()
        
        if problem.isGoalState(current_state):
            return path
        
        if current_state in visited:
            continue
            
        visited.add(current_state)
        
        successors = problem.getSuccessors(current_state)
        current_cost = problem.getCostOfActions(path)
        for successor_state, action, step_cost in successors:
            if successor_state not in visited:
                new_path = path + [action]
                new_cost = current_cost + step_cost
                pq.push((successor_state, new_path), new_cost)
    
    return []  # No solution found

def nullHeuristic(state, problem=None):
    """
    A heuristic function estimates the cost from the current state to the nearest
    goal in the provided SearchProblem.  This heuristic is trivial.
    """
    return 0

def aStarSearch(problem: SearchProblem, heuristic=nullHeuristic):
    """Search the node that has the lowest combined cost and heuristic first."""
    "*** YOUR CODE HERE ***"
    pq = util.PriorityQueue()
    pq.push((problem.getStartState(), []), 0)
    visited = set()
    best_cost = {problem.getStartState(): 0}

    while not pq.isEmpty():
        current_state, path = pq.pop()
        current_cost = problem.getCostOfActions(path)

        # base case 1: find the goal state
        if problem.isGoalState(current_state):
            return path
        
        # base case 2: find a visited state
        if problem.getCostOfActions(path) > best_cost[current_state]:
            continue

        # traverse all the adjacent nodes
        successors = problem.getSuccessors(current_state)
        current_cost = problem.getCostOfActions(path)

        for successor_state, action, step_cost in successors:

            # calculated combined cost with heuristic function
            actual_cost = current_cost + step_cost
            heuristic_cost = heuristic(successor_state, problem)
            combined_cost = actual_cost + heuristic_cost

            new_path = path + [action]

            #  updated pq only when we found a better path
            if successor_state not in best_cost or combined_cost < best_cost[successor_state]:
                best_cost[successor_state] = actual_cost
                pq.push((successor_state, new_path), combined_cost)
    
    return [] # No solution found




# Abbreviations
bfs = breadthFirstSearch
dfs = depthFirstSearch
astar = aStarSearch
ucs = uniformCostSearch
