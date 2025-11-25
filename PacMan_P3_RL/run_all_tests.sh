#!/bin/bash
echo "======================================================================"
echo "       COMPLETE TEST SUITE FOR REINFORCEMENT LEARNING PROJECT        "
echo "======================================================================"
echo ""

cd /Users/dako/Documents/100-Academics/5100\ AI_Fdn/PacMan_P3_RL

echo "Running ALL autograder tests..."
echo ""
python autograder.py

echo ""
echo "======================================================================"
echo "                         TEST RESULTS SUMMARY                        "
echo "======================================================================"
echo ""
echo "If all tests passed, you should see:"
echo "  ✓ Question 1: Value Iteration (6 points)"
echo "  ✓ Question 2: Policies (5 points)"
echo "  ✓ Question 3: Q-Learning (6 points)"
echo "  ✓ Question 4: Epsilon Greedy (2 points)"
echo "  ✓ Question 5: Q-Learning and Pacman (2 points)"
echo "  ✓ Question 6: Approximate Q-Learning (4 points)"
echo ""
echo "Total: 25 points"
echo ""
echo "======================================================================"
echo "To submit your solution, upload these files to Gradescope:"
echo "  - valueIterationAgents.py"
echo "  - qlearningAgents.py"
echo "  - analysis.py"
echo "======================================================================"
