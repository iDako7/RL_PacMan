#!/bin/bash
echo "Testing Question 5: Q-Learning and Pacman"
echo "=========================================="
echo ""

cd /Users/dako/Documents/100-Academics/5100\ AI_Fdn/PacMan_P3_RL

echo "Question 5 uses the QLearningAgent we already implemented."
echo "It should work with Pacman if Q3 and Q4 passed."
echo ""

echo "Running autograder for Question 5..."
python autograder.py -q q5

echo ""
echo "If you want to see Pacman learning in action:"
echo "python pacman.py -p PacmanQAgent -x 2000 -n 2010 -l smallGrid"
echo ""
echo "The first 2000 games are training (no display), last 10 are testing."
