import os
import psutil

def get_safe_physical_cores():
    safe_cores = []
    # Linux keeps topology info in /sys/devices/system/cpu/cpuX/topology/
    # We look for unique 'core_id' entries
    try:
        cpu_path = "/sys/devices/system/cpu/"
        cores_found = {}

        # List all directories starting with 'cpu' followed by a digit
        cpu_dirs = [d for d in os.listdir(cpu_path) if d.startswith("cpu") and d[3:].isdigit()]

        for cpu_dir in sorted(cpu_dirs, key=lambda x: int(x[3:])):
            cpu_id = int(cpu_dir[3:])
            # Get the physical core ID this logical processor belongs to
            with open(os.path.join(cpu_path, cpu_dir, "topology/core_id"), 'r') as f:
                core_id = f.read().strip()

            # If we haven't seen this physical core yet, this is the 'primary' thread
            if core_id not in cores_found:
                cores_found[core_id] = cpu_id
                safe_cores.append(cpu_id)

        # Optional: Remove Core 0 if you have enough cores (to avoid OS noise)
        if len(safe_cores) > 1 and 0 in safe_cores:
            safe_cores.remove(0)

    except Exception as e:
        print(f"Auto-detection failed ({e}), falling back to psutil...")
        # Fallback for non-Linux or permission issues
        safe_cores = list(range(psutil.cpu_count(logical=False)))

    return sorted(safe_cores)
