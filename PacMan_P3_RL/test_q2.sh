#!/bin/bash
echo "Testing Question 2 Parameters"
echo "=============================="
echo ""

# Test the autograder for Q2
echo "Running autograder for Question 2..."
cd /Users/dako/Documents/100-Academics/5100\ AI_Fdn/PacMan_P3_RL
python autograder.py -q q2

echo ""
echo "You can also manually verify each policy with these commands:"
echo ""
echo "2a: python gridworld.py -g DiscountGrid -a value --discount 0.2 --noise 0.0 --livingReward -0.1"
echo "2b: python gridworld.py -g DiscountGrid -a value --discount 0.3 --noise 0.3 --livingReward -0.01"
echo "2c: python gridworld.py -g DiscountGrid -a value --discount 0.9 --noise 0.0 --livingReward -0.01"
echo "2d: python gridworld.py -g DiscountGrid -a value --discount 0.9 --noise 0.3 --livingReward -0.01"
echo "2e: python gridworld.py -g DiscountGrid -a value --discount 0.9 --noise 0.0 --livingReward 1.0"
