# valueIterationAgents.py
# -----------------------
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


# valueIterationAgents.py
# -----------------------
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


import mdp, util

from learningAgents import ValueEstimationAgent
import collections

class ValueIterationAgent(ValueEstimationAgent):
    """
        * Please read learningAgents.py before reading this.*

        A ValueIterationAgent takes a Markov decision process
        (see mdp.py) on initialization and runs value iteration
        for a given number of iterations using the supplied
        discount factor.
    """
    def __init__(self, mdp: mdp.MarkovDecisionProcess, discount = 0.9, iterations = 100):
        """
          Your value iteration agent should take an mdp on
          construction, run the indicated number of iterations
          and then act according to the resulting policy.

          Some useful mdp methods you will use:
              mdp.getStates()
              mdp.getPossibleActions(state)
              mdp.getTransitionStatesAndProbs(state, action)
              mdp.getReward(state, action, nextState)
              mdp.isTerminal(state)
        """
        self.mdp = mdp
        self.discount = discount
        self.iterations = iterations
        self.values = util.Counter() # A Counter is a dict with default 0
        self.runValueIteration()

    def runValueIteration(self):
        """
          Run the value iteration algorithm. Note that in standard
          value iteration, V_k+1(...) depends on V_k(...)'s.
        """
        # Run value iteration for the specified number of iterations
        for iteration in range(self.iterations):
            # Create a new Counter to store V_k+1 values
            newValues = util.Counter()
            
            # Update values for all states
            for state in self.mdp.getStates():
                # Terminal states keep value of 0
                if self.mdp.isTerminal(state):
                    newValues[state] = 0
                else:
                    # Compute the maximum Q-value across all possible actions
                    maxQValue = float('-inf')
                    actions = self.mdp.getPossibleActions(state)
                    
                    # Handle states with no possible actions
                    if len(actions) == 0:
                        newValues[state] = 0
                    else:
                        for action in actions:
                            # Compute Q-value directly using current values
                            qValue = 0
                            for nextState, prob in self.mdp.getTransitionStatesAndProbs(state, action):
                                reward = self.mdp.getReward(state, action, nextState)
                                # Use values from previous iteration (self.values)
                                qValue += prob * (reward + self.discount * self.values[nextState])
                            maxQValue = max(maxQValue, qValue)
                        newValues[state] = maxQValue
            
            # Update values using batch version (V_k+1 computed from fixed V_k)
            self.values = newValues

    def getValue(self, state):
        """
          Return the value of the state (computed in __init__).
        """
        return self.values[state]

    def computeQValueFromValues(self, state, action):
        """
          Compute the Q-value of action in state from the
          value function stored in self.values.
        """
        # Q(s,a) = sum over s' of T(s,a,s')[R(s,a,s') + gamma * V(s')]
        qValue = 0
        
        # Get all possible next states and their probabilities
        for nextState, prob in self.mdp.getTransitionStatesAndProbs(state, action):
            # Get immediate reward
            reward = self.mdp.getReward(state, action, nextState)
            # Add contribution from this transition
            qValue += prob * (reward + self.discount * self.values[nextState])
        
        return qValue

    def computeActionFromValues(self, state):
        """
          The policy is the best action in the given state
          according to the values currently stored in self.values.

          You may break ties any way you see fit.  Note that if
          there are no legal actions, which is the case at the
          terminal state, you should return None.
        """
        # Terminal states have no actions
        if self.mdp.isTerminal(state):
            return None
        
        # Get all possible actions from this state
        actions = self.mdp.getPossibleActions(state)
        
        # If no actions available, return None
        if len(actions) == 0:
            return None
        
        # Find the action with maximum Q-value
        bestAction = None
        bestQValue = float('-inf')
        
        for action in actions:
            qValue = self.computeQValueFromValues(state, action)
            if qValue > bestQValue:
                bestQValue = qValue
                bestAction = action
        
        return bestAction

    def getPolicy(self, state):
        return self.computeActionFromValues(state)

    def getAction(self, state):
        "Returns the policy at the state (no exploration)."
        return self.computeActionFromValues(state)

    def getQValue(self, state, action):
        return self.computeQValueFromValues(state, action)
