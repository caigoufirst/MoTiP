"""Dependency-free, lossless indexed PNG for exact categorical D rasters."""
import os,struct,zlib
import numpy as np
COLORS=('ffffff','1f77b4','aec7e8','ff7f0e','ffbb78','2ca02c','98df8a','d62728','ff9896',
        '9467bd','c5b0d5','8c564b','c49c94','e377c2','f7b6d2','7f7f7f','c7c7c7',
        'bcbd22','dbdb8d','17becf','9edae5')

def categorical_png(path,states):
    data=np.asarray(states)
    if data.ndim!=2 or np.any((data<-1)|(data>=20)): raise ValueError('invalid S raster')
    def chunk(tag,payload):
        return struct.pack('>I',len(payload))+tag+payload+struct.pack('>I',zlib.crc32(tag+payload)&0xffffffff)
    indices=(data+1).astype(np.uint8)
    raw=b''.join(b'\0'+row.tobytes() for row in indices)
    png=b'\x89PNG\r\n\x1a\n'+chunk(b'IHDR',struct.pack('>IIBBBBB',data.shape[1],data.shape[0],8,3,0,0,0))
    png+=chunk(b'PLTE',bytes.fromhex(''.join(COLORS)))+chunk(b'tRNS',b'\0'+b'\xff'*20)
    png+=chunk(b'IDAT',zlib.compress(raw,6))+chunk(b'IEND',b'')
    pending=path.with_suffix('.pending.png')
    with pending.open('wb') as f: f.write(png); f.flush(); os.fsync(f.fileno())
    os.replace(pending,path)
