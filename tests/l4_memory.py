"""Sample per-process GPU memory in a separate pass on an idle L4."""
import subprocess
import sys
import time
import pynvml as nv

nv.nvmlInit()
device = nv.nvmlDeviceGetHandleByIndex(0)
print('n,mode,batch,k,peak_mib,samples')
for n in (100000, 1000000, 2500000):
    for mode in ('fusion', 'cublas', '8', 'single', 'dual', 'faiss'):
        command = ([sys.executable, 'tests/flatip.py', str(n), '1', '--memory'] if mode == 'faiss'
                   else ['build/sweep', str(n), '128', '1', 'profile', mode, '32', '1024'])
        with subprocess.Popen(command, stdout=subprocess.DEVNULL) as proc:
            samples = []
            while proc.poll() is None:
                samples.extend(p.usedGpuMemory for p in nv.nvmlDeviceGetComputeRunningProcesses(device)
                               if p.pid == proc.pid and p.usedGpuMemory is not None)
                time.sleep(.005)
            if proc.returncode or not samples:
                raise RuntimeError(command)
            print(n, mode, 32, 1024, max(samples)/2**20, len(samples), sep=',', flush=True)
nv.nvmlShutdown()
