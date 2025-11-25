#!/bin/bash
echo "Testing Q-Learning Implementation"
echo "=================================="
echo ""

cd /Users/dako/Documents/100-Academics/5100\ AI_Fdn/PacMan_P3_RL

echo "Test 1: Running autograder for Question 3 (Q-Learning basics)"
echo "-------------------------------------------------------------"
python autograder.py -q q3

echo ""
echo "Test 2: Running autograder for Question 4 (Epsilon Greedy)"
echo "---------------------------------------------------------"
python autograder.py -q q4

echo ""
echo "Test 3: Visual test with Gridworld"
echo "----------------------------------"
echo "You can manually test with:"
echo "python gridworld.py -a q -k 5 -m   # Manual control"
echo "python gridworld.py -a q -k 100    # 100 episodes with epsilon=0.3"
echo ""

echo "Test 4: Test Q-learning with crawler"
echo "------------------------------------"
echo "Run: python crawler.py"
echo "This should work now that Q-learning is implemented"
