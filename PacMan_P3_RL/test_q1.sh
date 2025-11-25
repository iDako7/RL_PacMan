#!/bin/bash
echo "Testing Value Iteration Implementation"
echo "======================================="
echo ""
echo "Test 1: Running autograder for Q1"
python autograder.py -q q1

echo ""
echo "Test 2: Running GridWorld with 5 iterations"
python gridworld.py -a value -i 5

echo ""
echo "Test 3: Running GridWorld with 100 iterations and 10 episodes"
python gridworld.py -a value -i 100 -k 10
