#!/usr/bin/env python
"""
Test script to find optimal parameters for Question 2
Run each configuration and observe the resulting policy
"""

import subprocess
import sys

def test_params(discount, noise, living_reward, description):
    """Test a parameter configuration"""
    print(f"\n{description}")
    print(f"Parameters: discount={discount}, noise={noise}, living_reward={living_reward}")
    
    cmd = [
        'python', 'gridworld.py',
        '-g', 'DiscountGrid',
        '-a', 'value',
        '--discount', str(discount),
        '--noise', str(noise),
        '--livingReward', str(living_reward),
        '-i', '100',  # iterations
        '-t',  # text display
        '-q'   # quiet mode
    ]
    
    # Run the command
    result = subprocess.run(cmd, capture_output=True, text=True, 
                          cwd='/Users/dako/Documents/100-Academics/5100 AI_Fdn/PacMan_P3_RL')
    
    # Parse output to see if it matches expected behavior
    output = result.stdout
    print("Output snippet:")
    lines = output.split('\n')
    for line in lines[-20:]:  # Last 20 lines
        if 'VALUES' in line or 'Policy' in line or 'V(' in line:
            print(line)
    
    return output

# Test configurations based on understanding of the problem
print("=" * 60)
print("QUESTION 2 - FINDING OPTIMAL PARAMETERS")
print("=" * 60)

print("\nUnderstanding the DiscountGrid:")
print("""
Based on the test file, the grid looks like:
  Row 4:  -10    _   10    _    _  
  Row 3:  -10    _    #    _    _
  Row 2:  -10    _    1    _    _  (close exit = +1)
  Row 1:  -10    _    #    #    _
  Row 0:  -10    S    _    _    _  (S = start)
  
  - Cliff (-10) is entire left column
  - Close exit (+1) is in middle 
  - Distant exit (+10) is at top
  - Walls (#) block some paths
""")

# Question 2a: Prefer close exit (+1), risking cliff
print("\n" + "="*60)
print("2a: Prefer close exit (+1), risking cliff")
print("Strategy: Low discount (immediate rewards), no noise (deterministic)")
discount_a = 0.2
noise_a = 0.0
living_a = 0.0
test_params(discount_a, noise_a, living_a, "Testing 2a")

# Question 2b: Prefer close exit (+1), avoiding cliff
print("\n" + "="*60)
print("2b: Prefer close exit (+1), avoiding cliff")
print("Strategy: Moderate discount, high noise (avoid risky paths)")
discount_b = 0.3
noise_b = 0.3
living_b = 0.0
test_params(discount_b, noise_b, living_b, "Testing 2b")

# Question 2c: Prefer distant exit (+10), risking cliff
print("\n" + "="*60)
print("2c: Prefer distant exit (+10), risking cliff")
print("Strategy: High discount (value future), no noise")
discount_c = 0.9
noise_c = 0.0
living_c = 0.0
test_params(discount_c, noise_c, living_c, "Testing 2c")

# Question 2d: Prefer distant exit (+10), avoiding cliff
print("\n" + "="*60)
print("2d: Prefer distant exit (+10), avoiding cliff")
print("Strategy: High discount, high noise (safe path to +10)")
discount_d = 0.9
noise_d = 0.3
living_d = 0.0
test_params(discount_d, noise_d, living_d, "Testing 2d")

# Question 2e: Avoid all exits (never terminate)
print("\n" + "="*60)
print("2e: Avoid both exits and cliff (never terminate)")
print("Strategy: Any discount, no noise, positive living reward")
discount_e = 0.9
noise_e = 0.0
living_e = 1.0
test_params(discount_e, noise_e, living_e, "Testing 2e")

print("\n" + "="*60)
print("SUMMARY OF PARAMETERS:")
print(f"2a: ({discount_a}, {noise_a}, {living_a})")
print(f"2b: ({discount_b}, {noise_b}, {living_b})")
print(f"2c: ({discount_c}, {noise_c}, {living_c})")
print(f"2d: ({discount_d}, {noise_d}, {living_d})")
print(f"2e: ({discount_e}, {noise_e}, {living_e})")
