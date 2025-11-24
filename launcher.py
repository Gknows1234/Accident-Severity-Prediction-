"""
US Accidents ML Analysis - Launcher
Choose between GPU and CPU versions
"""

import subprocess
import sys

print("\n" + "="*80)
print("US ACCIDENTS ML ANALYSIS - LAUNCHER")
print("="*80)
print("\nChoose your preferred version:\n")
print("  1. CPU Version (Recommended for most systems)")
print("  2. GPU Version (Requires NVIDIA GPU with CUDA)")
print("  3. Exit")
print("-"*80)

choice = input("Enter choice (1-3): ").strip()

if choice == '1':
    print("\n[OK] Starting CPU Version...\n")
    subprocess.run([sys.executable, 'us_accidents_cpu.py'])
elif choice == '2':
    print("\n[OK] Starting GPU Version...\n")
    subprocess.run([sys.executable, 'us_accidents_gpu.py'])
elif choice == '3':
    print("\n[OK] Goodbye!\n")
else:
    print("\n[ERROR] Invalid choice!\n")
