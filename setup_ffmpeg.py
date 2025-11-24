import os
import sys
import imageio_ffmpeg
import stat

def setup_ffmpeg():
    # Get the actual binary path
    ffmpeg_src = imageio_ffmpeg.get_ffmpeg_exe()
    print(f"Found ffmpeg at: {ffmpeg_src}")
    
    # Create local bin directory
    bin_dir = os.path.abspath("bin")
    os.makedirs(bin_dir, exist_ok=True)
    
    # Target path
    ffmpeg_dest = os.path.join(bin_dir, "ffmpeg")
    
    # Remove existing if any
    if os.path.exists(ffmpeg_dest):
        os.remove(ffmpeg_dest)
        
    # Create symlink
    try:
        os.symlink(ffmpeg_src, ffmpeg_dest)
        print(f"Created symlink: {ffmpeg_dest} -> {ffmpeg_src}")
        
        # Ensure executable
        st = os.stat(ffmpeg_dest)
        os.chmod(ffmpeg_dest, st.st_mode | stat.S_IEXEC)
        
        # Verify
        if os.path.exists(ffmpeg_dest):
            print("Setup successful.")
            return True
    except Exception as e:
        print(f"Error creating symlink: {e}")
        # Try copy as fallback
        import shutil
        try:
            shutil.copy2(ffmpeg_src, ffmpeg_dest)
            print(f"Copied binary to: {ffmpeg_dest}")
            return True
        except Exception as e2:
            print(f"Error copying binary: {e2}")
            return False

if __name__ == "__main__":
    setup_ffmpeg()

