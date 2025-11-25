# multiAgents.py
# --------------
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


from util import manhattanDistance
from game import Directions
import random, util

from game import Agent
from pacman import GameState

class ReflexAgent(Agent):
    """
    A reflex agent chooses an action at each choice point by examining
    its alternatives via a state evaluation function.

    The code below is provided as a guide.  You are welcome to change
    it in any way you see fit, so long as you don't touch our method
    headers.
    """


    def getAction(self, gameState: GameState):
        """
        You do not need to change this method, but you're welcome to.

        getAction chooses among the best options according to the evaluation function.

        Just like in the previous project, getAction takes a GameState and returns
        some Directions.X for some X in the set {NORTH, SOUTH, WEST, EAST, STOP}
        """
        # Collect legal moves and successor states
        legalMoves = gameState.getLegalActions()

        # Choose one of the best actions
        scores = [self.evaluationFunction(gameState, action) for action in legalMoves]
        bestScore = max(scores)
        bestIndices = [index for index in range(len(scores)) if scores[index] == bestScore]
        chosenIndex = random.choice(bestIndices) # Pick randomly among the best

        "Add more of your code here if you want to"

        return legalMoves[chosenIndex]

    def evaluationFunction(self, currentGameState: GameState, action):
        """
        Design a better evaluation function here.

        The evaluation function takes in the current and proposed successor
        GameStates (pacman.py) and returns a number, where higher numbers are better.

        The code below extracts some useful information from the state, like the
        remaining food (newFood) and Pacman position after moving (newPos).
        newScaredTimes holds the number of moves that each ghost will remain
        scared because of Pacman having eaten a power pellet.

        Print out these variables to see what you're getting, then combine them
        to create a masterful evaluation function.
        """
        # Useful information you can extract from a GameState (pacman.py)
        successorGameState = currentGameState.generatePacmanSuccessor(action)
        newPos = successorGameState.getPacmanPosition()
        newFood = successorGameState.getFood()
        newGhostStates = successorGameState.getGhostStates()
        newScaredTimes = [ghostState.scaredTimer for ghostState in newGhostStates]

        "*** YOUR CODE HERE ***"
        successorGameState = currentGameState.generatePacmanSuccessor(action)
        newPos = successorGameState.getPacmanPosition()
        newFood = successorGameState.getFood()
        newGhostStates = successorGameState.getGhostStates()
        newScaredTimes = [ghostState.scaredTimer for ghostState in newGhostStates]
        score = successorGameState.getScore()

        # Calculate distances to all food pellets
        foodList = newFood.asList()
        if foodList:
            foodDistances = [manhattanDistance(newPos, food) for food in foodList]
            minFoodDistance = min(foodDistances)
            score += 10.0 / (minFoodDistance + 1)  # Closer food increases score
        
            # Handle ghost interactions
            for i, ghostState in enumerate(newGhostStates):
                ghostPos = ghostState.getPosition()
                distance = manhattanDistance(newPos, ghostPos)

                if newScaredTimes[i] > 0:  # Ghost is scared
                    if distance > 0:
                        score += 200.0 / distance  # Closer scared ghost increases score
                else:  # Ghost is not scared
                    if distance < 2:
                        score -= 450  # Very close non-scared ghost decreases score significantly
                    elif distance < 5:
                        score -= 50.0 / distance  # Closer non-scared ghost decreases score
        return score
        

def scoreEvaluationFunction(currentGameState: GameState):
    """
    This default evaluation function just returns the score of the state.
    The score is the same one displayed in the Pacman GUI.

    This evaluation function is meant for use with adversarial search agents
    (not reflex agents).
    """
    return currentGameState.getScore()

class MultiAgentSearchAgent(Agent):
    """
    This class provides some common elements to all of your
    multi-agent searchers.  Any methods defined here will be available
    to the MinimaxPacmanAgent, AlphaBetaPacmanAgent & ExpectimaxPacmanAgent.

    You *do not* need to make any changes here, but you can if you want to
    add functionality to all your adversarial search agents.  Please do not
    remove anything, however.

    Note: this is an abstract class: one that should not be instantiated.  It's
    only partially specified, and designed to be extended.  Agent (game.py)
    is another abstract class.
    """

    def __init__(self, evalFn = 'scoreEvaluationFunction', depth = '2'):
        self.index = 0 # Pacman is always agent index 0
        self.evaluationFunction = util.lookup(evalFn, globals())
        self.depth = int(depth)

class MinimaxAgent(MultiAgentSearchAgent):
    """
    Your minimax agent (question 2)
    """

    def getAction(self, gameState: GameState):
        """
        Returns the minimax action from the current gameState using self.depth
        and self.evaluationFunction.

        Here are some method calls that might be useful when implementing minimax.

        gameState.getLegalActions(agentIndex):
        Returns a list of legal actions for an agent
        agentIndex=0 means Pacman, ghosts are >= 1

        gameState.generateSuccessor(agentIndex, action):
        Returns the successor game state after an agent takes an action

        gameState.getNumAgents():
        Returns the total number of agents in the game

        gameState.isWin():
        Returns whether or not the game state is a winning state

        gameState.isLose():
        Returns whether or not the game state is a losing state
        """
        "*** YOUR CODE HERE ***"
        def minimax(state, depth, agentIndex):
            if state.isWin() or state.isLose() or depth == 0:
                return self.evaluationFunction(state), None
            
            legalActions = state.getLegalActions(agentIndex)

            nextAgentIndex = (agentIndex + 1) % state.getNumAgents()
            nextDepth = depth - 1 if nextAgentIndex == 0 else depth

            # pacman's turn (maximizing player)
            if agentIndex == 0:
                maxScore = float('-inf')
                maxAction = None
                for action in legalActions:
                    successor = state.generateSuccessor(agentIndex, action)
                    score, _ = minimax(successor, nextDepth, nextAgentIndex)
                    if score > maxScore:
                        maxScore = score
                        maxAction = action
                return maxScore, maxAction
            
            # ghost's turn (minimizing player)
            else:
                minScore = float('inf')
                minAction = None
                for action in legalActions:
                    successor = state.generateSuccessor(agentIndex, action)
                    score, _ = minimax(successor, nextDepth, nextAgentIndex)
                    if score < minScore:
                        minScore = score
                        minAction = action
                return minScore, minAction
        _, action = minimax(gameState, self.depth, 0) 
        return action

class AlphaBetaAgent(MultiAgentSearchAgent):
    """
    Your minimax agent with alpha-beta pruning (question 3)
    """

    def getAction(self, gameState: GameState):
        """
        Returns the minimax action using self.depth and self.evaluationFunction
        """
        "*** YOUR CODE HERE ***"
        def alphaBeta(state, depth, agentIndex, alpha, beta):
            if state.isWin() or state.isLose() or depth == 0:
                return self.evaluationFunction(state), None
            
            legalActions = state.getLegalActions(agentIndex)

            nextAgent = (agentIndex + 1) % state.getNumAgents()
            depth = depth - 1 if nextAgent == 0 else depth

            # pacman's turn (maximizing player)
            if agentIndex == 0:
                maxScore = float('-inf')
                maxAction = None
                for action in legalActions:
                    successor = state.generateSuccessor(agentIndex, action)
                    score, _ = alphaBeta(successor, depth, nextAgent, alpha, beta)
                    if score > maxScore:
                        maxScore = score
                        maxAction = action
                    if maxScore > beta:
                        return maxScore, maxAction
                    alpha = max(alpha, maxScore)
                return maxScore, maxAction
            # ghost's turn (minimizing player)
            else:
                minScore = float('inf')
                minAction = None
                for action in legalActions:
                    successor = state.generateSuccessor(agentIndex, action)
                    score, _ = alphaBeta(successor, depth, nextAgent, alpha, beta)
                    if score < minScore:
                        minScore = score
                        minAction = action
                    if minScore < alpha:
                        return minScore, minAction
                    beta = min(beta, minScore)
                return minScore, minAction

        _, action = alphaBeta(gameState, self.depth, 0, float('-inf'), float('inf'))
        return action

class ExpectimaxAgent(MultiAgentSearchAgent):
    """
      Your expectimax agent (question 4)
    """

    def getAction(self, gameState: GameState):
        """
        Returns the expectimax action using self.depth and self.evaluationFunction

        All ghosts should be modeled as choosing uniformly at random from their
        legal moves.
        """
        "*** YOUR CODE HERE ***"
        def expectimax(state, depth, agentIndex):
            if state.isWin() or state.isLose() or depth == 0:
                return self.evaluationFunction(state), None
            
            legalActions = state.getLegalActions(agentIndex)

            nextAgent = (agentIndex + 1) % state.getNumAgents() 
            nextDepth = depth - 1 if nextAgent == 0 else depth

            if agentIndex == 0:  # pacman's turn (maximizing player)
                maxScore = float('-inf')
                maxAction = None
                for action in legalActions:
                    successor = state.generateSuccessor(agentIndex, action)
                    score, _ = expectimax(successor, nextDepth, nextAgent)
                    if score > maxScore:
                        maxScore = score
                        maxAction = action
                return maxScore, maxAction

            # ghost's turn (minimizing player)
            else:
                totalScore = 0
                for action in legalActions:
                    successor = state.generateSuccessor(agentIndex, action)
                    score, _ = expectimax(successor, nextDepth, nextAgent)
                    totalScore += score
                averageScore = totalScore / len(legalActions)
                return averageScore, None

        _, action = expectimax(gameState, self.depth, 0)
        return action

def betterEvaluationFunction(currentGameState: GameState):
    """
    Your extreme ghost-hunting, pellet-nabbing, food-gobbling, unstoppable
    evaluation function (question 5).

    DESCRIPTION: <write something here so we know what you did>
    """
    "*** YOUR CODE HERE ***"
    pacmanPos = currentGameState.getPacmanPosition()
    newFood = currentGameState.getFood()
    ghostStates = currentGameState.getGhostStates()
    capsules = currentGameState.getCapsules()
    score = currentGameState.getScore()

    # feature 1: distance to the closest food
    foodList = newFood.asList()
    if foodList:
        foodDistances = [manhattanDistance(pacmanPos, food) for food in foodList]
        nearestFoodDistance = min(foodDistances)
        score += 10.0 / (nearestFoodDistance + 1)  # +1 to avoid division by zero

    # feature 2: remaining food count
    foodCount = len(foodList)
    score -= 4 * foodCount  # each remaining food decreases score


    # feature 3 and 4: ghost distances and scared times
    for ghostState in ghostStates:
        ghostPos = ghostState.getPosition()
        distance = manhattanDistance(pacmanPos, ghostPos)
        scaredTime = ghostState.scaredTimer

        if scaredTime > 0:  # Ghost is scared
            if distance < scaredTime:
                score += 200.0 / (distance + 1)  # Closer scared ghost increases score
        else:  # Ghost is not scared
            if distance < 2:
                score -= 999  # Very close non-scared ghost decreases score significantly
            elif distance < 5:
                score -= 50.0 / distance  # Closer non-scared ghost decreases score

    # feature 5: remaining capsules
    if capsules:
        capsuleDistances = [manhattanDistance(pacmanPos, cap) for cap in capsules]
        nearestCapsuleDistance = min(capsuleDistances)

        ghostNearby = any(manhattanDistance(pacmanPos, ghostState.getPosition()) < 5 for ghostState in ghostStates if ghostState.scaredTimer == 0)
        if ghostNearby:
            score += 50.0 / (nearestCapsuleDistance + 1)  # Closer capsule increases score if ghost is nearby
        else:
            score += 20.0 / (nearestCapsuleDistance + 1)  # Closer capsule increases score
    
    return score
# Abbreviation
better = betterEvaluationFunction
