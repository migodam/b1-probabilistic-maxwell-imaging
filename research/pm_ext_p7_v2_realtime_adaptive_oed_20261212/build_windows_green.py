"""Build the P7 four-RHS SIMD kernel as a Windows x64 PE library on macOS.

Use the same green12.dylib basename as simd.py. Do not overwrite the Mac
binary. Zig 0.14.1 can be installed locally under W/solverdev/vendor.
"""
import argparse
import cmath
import math
import os
from pathlib import Path
import shutil
import struct
import subprocess

HERE = Path(__file__).resolve().parent
SRC = HERE.parent/'pm_ext_p7_adaptive_codebook_20261212'/'green12.cpp'
ROOT = Path(os.environ.get('P7V2_RUN', HERE.parents[1]/'.artifacts'/HERE.name))
DEFAULT = ROOT/'solverdev'


def standalone():
    """Preserve all FFT loops. Replace the two libc++ dependencies at compile time."""
    source = SRC.read_text()
    source = source[source.index('using V ='):]
    alias = 'using F=std::complex<float>;'
    assert source.count(alias)==1 and source.count('extern "C" void apply12')==1
    source = source.replace(alias, '''
struct F {
    float re, im;
    constexpr F(float x,float y):re(x),im(y) {}
    constexpr float real() const {return re;}
    constexpr float imag() const {return im;}
};
static_assert(sizeof(F)==8 && alignof(F)==4);
#if defined(_WIN32)
extern "C" { int _fltused=0; }
#endif
''')
    assert "F(std::cos(i*M_PI/12.),-std::sin(i*M_PI/12.))" in source
    offsets=[]
    for k in range(24):
        theta=math.pi*k/12
        re,im=math.cos(theta),-math.sin(theta)
        assert abs(complex(re,im)-cmath.exp(-2j*math.pi*k/24))<1.e-14
        offsets.append('{'+re.hex()+'f,'+im.hex()+'f}')
    table='struct Twiddle { F w[24]; };\nconstexpr Twiddle tw={{'+',\n'.join(offsets)+'}};\n'
    source=source[:source.index('struct Twiddle{')]+table+source[source.index('inline C mul24'):]
    return source


def inspect_dll(path):
    b=path.read_bytes()
    def u32(n):return struct.unpack_from('<I',b,n)[0]
    def u16(n):return struct.unpack_from('<H',b,n)[0]
    pos=u32(60)
    assert b[pos:pos+4]==b'PE\0\0' and u16(pos+4)==0x8664
    assert u16(pos+22)&0x2000 and u16(pos+24)==0x20b
    sections=pos+24+u16(pos+20)
    def offset(rva):
        for i in range(u16(pos+6)):
            base=sections+40*i
            start=u32(base+12)
            if start<=rva<start+u32(base+16):
                return u32(base+20)+rva-start
        raise ValueError('Unmapped RVA')
    dirs=pos+24+112
    export=offset(u32(dirs))
    names=offset(u32(export+32))
    symbols=[b[offset(u32(names+4*i)):].split(b'\0',1)[0].decode()
             for i in range(u32(export+24))]
    assert symbols==['apply12'] and u32(dirs+8)==0, symbols
    print('PE32+ x86-64, sole export apply12, no imported libraries',path,len(b),'bytes')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,default=DEFAULT)
    p.add_argument('--zig',type=Path)
    args=p.parse_args()
    out=args.out.resolve()
    out.mkdir(exist_ok=True,parents=True)
    if out==ROOT.resolve():
        raise ValueError('The host library must be kept separate')
    env=os.environ.copy()
    env.update(ZIG_GLOBAL_CACHE_DIR=str(out/'zig-global'),ZIG_LOCAL_CACHE_DIR=str(out/'zig-local'),
               TMPDIR=str(out))
    zig=args.zig or out/'vendor'/'ziglang'/'zig'
    zig=zig.resolve()
    if not zig.is_file():zig=Path(shutil.which('zig') or '/missing/zig')
    src=out/'green12_win.cpp'
    src.write_text(standalone())
    target='x86_64-windows-msvc'
    def run(*cmd):subprocess.run([str(zig),*cmd],check=True,cwd=out,env=env)
    run('cc','-x','c++','-target',target,'-std=c++17','-O3','-ffp-contract=fast',
        '-mavx2','-mfma','-ffreestanding','-fno-exceptions','-fno-rtti','-fno-stack-protector',
        '-fno-sanitize=all','-c',src.name,'-o','green12.obj')
    import json
    lib=Path(json.loads(subprocess.check_output([str(zig),'env'],env=env))['lib_dir']).resolve()
    run('build-obj',str(lib/'compiler_rt'/'stack_probe.zig'),'-O','ReleaseFast',
        '-target',target,'-femit-bin=stack_probe.obj','-fno-compiler-rt')
    run('lld-link','/dll','/noentry','/nodefaultlib','/machine:x64','/export:apply12',
        '/out:green12.dylib','green12.obj','stack_probe.obj')
    inspect_dll(out/'green12.dylib')


if __name__=='__main__':
    main()
