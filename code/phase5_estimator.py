"""SCE 672 Phase 5: static three-tag bearing/range estimator.

Coordinates: initial camera (0,0), +x toward tag 1, +y left.
One independent initial range and one odometry travel are entered as priors.
Each frame supplies relative bearings z2=beta2-beta1 and z3=beta3-beta1.
"""
import argparse
import math
import numpy as np


def wrap(angle):
    return math.atan2(math.sin(angle), math.cos(angle))


def initialize(range_camera_m, odom_m, sigma_range_m, sigma_travel_m,
               first_halfway_z2, first_halfway_z3):
    if not (range_camera_m > odom_m > 0 and sigma_range_m > 0
            and sigma_travel_m > 0):
        raise ValueError('Need D > s > 0 and positive uncertainties')
    depth = range_camera_m - odom_m
    x = np.array([range_camera_m, odom_m,
                  depth * math.tan(first_halfway_z2),
                  depth * math.tan(first_halfway_z3)], dtype=float)
    P = np.diag([sigma_range_m**2, sigma_travel_m**2, 0.3**2, 0.3**2])
    return x, P


def correction(x, P, z, tag, stop, R, gate=3.84):
    """K11-K24: one independent relative bearing; no process noise."""
    if tag not in (2, 3) or stop not in ('start', 'halfway'):
        raise ValueError('Tag must be 2/3; stop must be start/halfway')
    if not math.isfinite(z) or R <= 0:
        raise ValueError('Invalid bearing or variance')
    x = np.asarray(x, dtype=float)
    P = np.asarray(P, dtype=float)
    if x.shape != (4,) or P.shape != (4, 4):
        raise ValueError('Need a four-state x and 4x4 P')
    y_index = tag
    a = x[0] - (x[1] if stop == 'halfway' else 0)
    if a <= 0:
        raise ValueError('Tag line must be ahead of this stop')
    y = x[y_index]
    q = a*a + y*y
    h = math.atan2(y, a)
    e = wrap(z - h)
    H = np.zeros(4)
    H[0] = -y/q
    H[1] = y/q if stop == 'halfway' else 0
    H[y_index] = a/q
    g = P @ H
    S = float(H @ g + R)
    if S <= 0:
        raise ValueError('Innovation variance must be positive')
    d2 = e*e/S
    record = {'tag': tag, 'stop': stop, 'e': e, 'S': S,
              'd2': d2, 'accepted': d2 <= gate}
    if d2 > gate:
        return x.copy(), P.copy(), record
    K = g/S
    updated_x = x + K*e
    updated_P = P - np.outer(g,g)/S
    updated_P = (updated_P + updated_P.T)/2
    if not np.all(np.diag(updated_P) <= np.diag(P) + 1e-12):
        raise ArithmeticError('Update grew a variance')
    if np.linalg.eigvalsh(updated_P).min() < -1e-11:
        raise ArithmeticError('Covariance is not positive semidefinite')
    record['K'] = K
    return updated_x, updated_P, record


def pair_distances(x, P):
    y2, y3 = x[2], x[3]
    return {'12': (abs(y2), math.sqrt(max(0.,P[2,2]))),
            '13': (abs(y3), math.sqrt(max(0.,P[3,3]))),
            '23': (abs(y2-y3), math.sqrt(max(0.,P[2,2]+P[3,3]-2*P[2,3])))}


def worked_example():
    # Bearing values printed on page 5 of the Phase 5 brief.
    zs = {('start',2):0.244979, ('start',3):-0.185348,
          ('halfway',2):0.484478, ('halfway',3):-0.375961}
    x,P = initialize(2.520,1.260,0.126,0.0252,
                     zs['halfway',2],zs['halfway',3])
    assert np.allclose(x, [2.520,1.260,0.663158,-0.497368], atol=2e-6)
    one_x,one_P,record = correction(x,P,zs['start',2],2,'start',0.002**2)
    assert record['accepted'] and abs(record['e']+0.012345)<2e-6
    assert abs(record['S']-0.01255142)<3e-6
    assert abs(one_x[2]-0.6303)<0.001
    assert abs(one_x[0]-2.5215)<0.001
    print('Worked example: first update PASS')
    print(f"  e={record['e']:.6f}, S={record['S']:.8f}, "
          f"D={one_x[0]:.4f}, y2={one_x[2]:.4f}")
    # One pass processes the four distinct example readings exactly once.
    # Further passes are illustrative only: they reuse the same four numbers
    # and cannot be treated as independent experimental observations.
    x,P = initialize(2.520,1.260,0.126,0.0252,
                     zs['halfway',2],zs['halfway',3])
    for stop,tag in [('start',2),('start',3),('halfway',2),('halfway',3)]:
        x,P,_=correction(x,P,zs[stop,tag],tag,stop,0.002**2)
    assert abs(x[0]-2.410)<0.012 and abs(x[1]-1.270)<0.012
    pairs=pair_distances(x,P)
    assert abs(pairs['23'][0]-1.053)<0.02
    print('Worked example: one pass PASS')
    print(f"  D={x[0]:.4f}, s={x[1]:.4f}, d23={pairs['23'][0]:.4f}")

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--self-test',action='store_true')
    args=parser.parse_args()
    if args.self_test:
        worked_example()
    else:
        parser.error('Run --self-test; live data loader is a later step')
