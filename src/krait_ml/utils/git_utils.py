import subprocess

def get_git_hash():
    try:
        hash = subprocess.check_output(['git', 'rev-parse', '--short', 'HEAD']).decode('ascii').strip()
        return hash
    except Exception:
        return None
