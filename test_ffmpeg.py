import os
import sys
import subprocess
import imageio_ffmpeg

print(f"Original PATH: {os.environ['PATH']}")

ffmpeg_path = imageio_ffmpeg.get_ffmpeg_exe()
print(f"FFmpeg binary path: {ffmpeg_path}")

ffmpeg_dir = os.path.dirname(ffmpeg_path)
print(f"FFmpeg directory: {ffmpeg_dir}")

os.environ["PATH"] += os.pathsep + ffmpeg_dir
print(f"Updated PATH: {os.environ['PATH']}")

try:
    # Try running ffmpeg from shell to see if it's found
    output = subprocess.check_output(["ffmpeg", "-version"], stderr=subprocess.STDOUT)
    print("Success! ffmpeg found via shell.")
    print(output.decode()[:200])
except Exception as e:
    print(f"Error running ffmpeg via shell: {e}")

try:
    # Try running via absolute path
    output = subprocess.check_output([ffmpeg_path, "-version"], stderr=subprocess.STDOUT)
    print("Success! ffmpeg found via absolute path.")
except Exception as e:
    print(f"Error running ffmpeg via absolute path: {e}")
