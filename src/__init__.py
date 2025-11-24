import os
import sys

# Add local bin directory to PATH for ffmpeg
bin_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'bin'))
if os.path.exists(bin_dir):
    os.environ["PATH"] += os.pathsep + bin_dir
    # print(f"Added local bin to PATH: {bin_dir}")
else:
    print(f"Warning: Local bin directory not found at {bin_dir}")
