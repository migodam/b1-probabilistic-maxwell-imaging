"""Separate storage preparation and a fresh training process."""
from field import HERE,sys
import subprocess
if __name__=='__main__':
    for s in sys.argv[1:]:
        program,label=s.split('/')
        subprocess.run([sys.executable,'-B','-u',str(HERE/(program+'.py')),label],check=True)

