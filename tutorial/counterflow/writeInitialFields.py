#!/usr/bin/env python3
"""writeInitialFields.py - analytic initial fields of the counterflow benchmark.

Usage (from the case directory, after blockMesh):  python3 writeInitialFields.py N

Writes into 0/U, 0/Z and 0/Zvar (copied from 0.orig) the internal fields
  U    = (-a x, a/2 y, a/2 z), strain a = 100 1/s, plus a divergence-free 0.05 m/s
         perturbation with wavelength 20 mm (k = pi/0.01 1/m)
  Z    = 0.5 (1 - tanh((x + 0.2 mm sin(k y) sin(k z)) / 1 mm)): fuel side Z = 1 at x < 0
  Zvar = 0.01 Z (1 - Z)
and sets the value of U on the lateral patch "sides" to the same U expression at the
face centres, so that the initial boundary flux matches the interior strain field.
T, p and p_rgh stay uniform as in 0.orig (292 K, 99000 Pa).

Cell and face centres are computed for the single uniform block of
system/blockMeshDict (20 mm cube centred at the origin, N^3 cells): cells are
numbered with x fastest, then y, then z; the "sides" faces are, in order,
y = -10 mm and y = +10 mm (x outer, z inner loop), then z = -10 mm and z = +10 mm
(x outer, y inner loop), which is the blockMesh ordering for the face list of the
"sides" patch. Python 3 standard library only.

SPUMA v2512 setExprFields and setExprBoundaryFields create no device memory pool and
abort on the first field allocation, so they are not used here.
"""
import math
import re
import sys

L = 0.01                    # half side [m]
K = math.pi/0.01            # perturbation wavenumber [1/m]


def U(x, y, z):
    return (-100.0*x,
            50.0*y + 0.05*math.sin(K*x)*math.sin(K*y)*math.cos(K*z),
            50.0*z - 0.05*math.sin(K*x)*math.cos(K*y)*math.sin(K*z))


def Z(x, y, z):
    return 0.5*(1.0 - math.tanh((x + 0.0002*math.sin(K*y)*math.sin(K*z))/0.001))


def vec(v):
    return '(%.12g %.12g %.12g)' % v


def nonuniform(kind, items):
    return 'nonuniform List<%s>\n%d\n(\n%s\n)' % (kind, len(items), '\n'.join(items))


def replace_once(text, pattern, repl, what):
    out, n = re.subn(pattern, lambda _: repl, text, count=1, flags=re.S)
    if n != 1:
        sys.exit('writeInitialFields: %s not found' % what)
    return out


def main():
    if len(sys.argv) != 2:
        sys.exit('usage: python3 writeInitialFields.py N')
    n = int(sys.argv[1])
    h = 2.0*L/n
    c = [-L + (i + 0.5)*h for i in range(n)]

    # Internal fields, x fastest
    u, zf, zv = [], [], []
    for zc in c:
        for yc in c:
            for xc in c:
                u.append(vec(U(xc, yc, zc)))
                z0 = Z(xc, yc, zc)
                zf.append('%.12g' % z0)
                zv.append('%.12g' % (0.01*z0*(1.0 - z0)))

    # Face centres of the "sides" patch
    sides = []
    for yb in (-L, L):
        for xc in c:
            for zc in c:
                sides.append(vec(U(xc, yb, zc)))
    for zb in (-L, L):
        for xc in c:
            for yc in c:
                sides.append(vec(U(xc, yc, zb)))

    for name, kind, items in (('U', 'vector', u), ('Z', 'scalar', zf), ('Zvar', 'scalar', zv)):
        path = '0/' + name
        with open(path) as f:
            text = f.read()
        text = replace_once(text, r'internalField\s+uniform\s+[^;]+;',
                            'internalField   ' + nonuniform(kind, items) + ';',
                            'internalField in ' + path)
        if name == 'U':
            text = replace_once(
                text, r'sides\s*\{[^}]*\}',
                'sides\n    {\n        type            pressureInletOutletVelocity;\n'
                '        value           ' + nonuniform('vector', sides) + ';\n    }',
                'patch sides in 0/U')
        with open(path, 'w') as f:
            f.write(text)
    print('writeInitialFields: N = %d, %d cells, %d faces on sides' % (n, len(u), len(sides)))


if __name__ == '__main__':
    main()
