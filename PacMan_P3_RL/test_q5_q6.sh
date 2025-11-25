#!/bin/bash
echo "Testing Questions 5 and 6"
echo "========================="
echo ""

cd /Users/dako/Documents/100-Academics/5100\ AI_Fdn/PacMan_P3_RL

echo "Test 1: Question 5 - Q-Learning with Pacman"
echo "-------------------------------------------"
python autograder.py -q q5

echo ""
echo "Test 2: Question 6 - Approximate Q-Learning"
echo "-------------------------------------------"
python autograder.py -q q6

echo ""
echo "Full Test: Running all questions (1-6)"
echo "--------------------------------------"
python autograder.py -q q1 -q q2 -q q3 -q q4 -q q5 -q q6

echo ""
echo "Manual Testing Commands:"
echo "========================"
echo ""
echo "Question 5 - See Pacman learning:"
echo "  python pacman.py -p PacmanQAgent -x 2000 -n 2010 -l smallGrid"
echo ""
echo "Question 6 - Approximate Q-Learning tests:"
echo "  1. With IdentityExtractor (should work same as regular Q-learning):"
echo "     python pacman.py -p ApproximateQAgent -x 2000 -n 2010 -l smallGrid"
echo ""
echo "  2. With SimpleExtractor on mediumGrid:"
echo "     python pacman.py -p ApproximateQAgent -a extractor=SimpleExtractor -x 50 -n 60 -l mediumGrid"
echo ""
echo "  3. With SimpleExtractor on mediumClassic (larger maze):"
echo "     python pacman.py -p ApproximateQAgent -a extractor=SimpleExtractor -x 50 -n 60 -l mediumClassic"
