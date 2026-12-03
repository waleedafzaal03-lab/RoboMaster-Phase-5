"""Analyze one SCE 672 Phase 5 trial from saved CSV/JSON (no robot commands).
Uses each relative bearing once, start frames followed by halfway frames.
Tape-measured tag separations are intentionally not read by this script.
"""
import argparse
import csv
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse
import numpy as np
from phase5_estimator import initialize, correction, pair_distances


def read_csv(path):
    with path.open(newline='') as file:
        return list(csv.DictReader(file))


def ellipse(ax, mean, covariance, color, label):
    eig, vectors=np.linalg.eigh(covariance)
    eig=np.maximum(eig,0)
    idx=np.argsort(eig)[::-1]
    eig=eig[idx]
    vectors=vectors[:,idx]
    angle=math.degrees(math.atan2(vectors[1,0],vectors[0,0]))
    e=Ellipse(mean, width=2*2.448*math.sqrt(eig[0]),
              height=2*2.448*math.sqrt(eig[1]), angle=angle,
              facecolor=color, edgecolor=color, alpha=0.14, linewidth=1.4,label=label)
    ax.add_patch(e)


def analyze(root):
    start=json.loads((root/'start.json').read_text())
    motion=json.loads((root/'motion.json').read_text())
    halfway=json.loads((root/'halfway.json').read_text())
    if motion['stop_reason']!='TARGET_REACHED':
        raise ValueError('Trial must have reached the halfway target')
    start_rows=read_csv(root/'start_bearings.csv')
    halfway_rows=read_csv(root/'halfway_bearings.csv')
    if len(start_rows)<1 or len(halfway_rows)<1:
        raise ValueError('Both viewpoint data are required')
    R=float(start['sigma_relative_bearing_rad'])**2
    x,P=initialize(float(start['range_camera_m']),float(motion['odom_forward_m']),
                   float(start['sigma_range_m']),float(start['sigma_travel_m']),
                   float(halfway_rows[0]['z2_rad']),float(halfway_rows[0]['z3_rad']))
    history=[]
    for stop,frames in [('start',start_rows),('halfway',halfway_rows)]:
        for number,row in enumerate(frames,1):
            for tag in (2,3):
                x,P,diagnostic=correction(x,P,float(row[f'z{tag}_rad']),tag,stop,R)
                history.append({'stop':stop,'frame':number,'tag':tag,
                                'accepted':int(diagnostic['accepted']),
                                'innovation_rad':diagnostic['e'],
                                'innovation_variance_rad2':diagnostic['S'],
                                'd2':diagnostic['d2'],
                                'D_m':x[0],'s_m':x[1],'y2_m':x[2],'y3_m':x[3],
                                'sigma_D_m':math.sqrt(max(0,P[0,0])),
                                'sigma_s_m':math.sqrt(max(0,P[1,1])),
                                'sigma_y2_m':math.sqrt(max(0,P[2,2])),
                                'sigma_y3_m':math.sqrt(max(0,P[3,3]))})
    accepted=[item['d2'] for item in history if item['accepted']]
    if not accepted:
        raise ValueError('All observations were rejected')
    pairs=pair_distances(x,P)
    result={'state':{'D_m':float(x[0]),'s_m':float(x[1]),'y2_m':float(x[2]),'y3_m':float(x[3])},
            'sigma_state_m':dict(zip(('D','s','y2','y3'),map(float,np.sqrt(np.maximum(0,np.diag(P)))))),
            'covariance_m2':P.tolist(),
            'tag_positions_m':{'1':[float(x[0]),0.0], '2':[float(x[0]),float(x[2])],
                               '3':[float(x[0]),float(x[3])]},
            'pair_distances_m':{p:{'estimate':float(v[0]),'sigma':float(v[1])} for p,v in pairs.items()},
            'prior_range_camera_m':float(start['range_camera_m']),
            'prior_odom_travel_m':float(motion['odom_forward_m']),
            'range_shift_m':float(x[0]-start['range_camera_m']),
            'travel_shift_m':float(x[1]-motion['odom_forward_m']),
            'start_frames':len(start_rows),'halfway_frames':len(halfway_rows),
            'updates_accepted':len(accepted),'updates_rejected':len(history)-len(accepted),
            'mean_accepted_d2':float(np.mean(accepted)),
            'halfway_tof_m_for_diagnostic_only':halfway['mean_halfway_tof_m'],
            'observed_odom_lateral_m':motion['odom_lateral_m'],
            'observed_heading_change_rad':motion['heading_change_rad']}
    out=root/'results'
    out.mkdir(exist_ok=True)
    (out/'estimate.json').write_text(json.dumps(result,indent=2)+'\n')
    with (out/'updates.csv').open('w',newline='') as file:
        w=csv.DictWriter(file,fieldnames=list(history[0]))
        w.writeheader();w.writerows(history)
    fig,ax=plt.subplots(figsize=(8,5.5))
    colors={'1':'#273c75','2':'#2378b5','3':'#e58032'}
    for label,idx in [('1',None),('2',2),('3',3)]:
        y=0 if idx is None else x[idx]
        pos=(x[0],y)
        if idx is None:
            cov=np.array([[P[0,0],0],[0,0.]])
        else:
            cov=P[np.ix_([0,idx],[0,idx])]
        ellipse(ax,pos,cov,colors[label],f'Tag {label}: 95% model region')
        ax.scatter(*pos,color=colors[label],zorder=4)
        ax.annotate(f'Tag {label} ({pos[0]:.3f}, {pos[1]:+.3f})',pos,
                    xytext=(-8,-16) if label == '2' else (-8,11),textcoords='offset points',ha='right',fontsize=9)
    ax.scatter([0,x[1]],[0,0],marker='x',color='black',s=70,zorder=5)
    ax.annotate('Camera start',(0,0),xytext=(4,-18),textcoords='offset points')
    ax.annotate('Halfway',(x[1],0),xytext=(4,-18),textcoords='offset points')
    ax.set(xlabel='Forward x from initial camera (m)',ylabel='Left y (m)',
           title=f'Phase 5 {root.name}: estimated three-tag map')
    ax.set_aspect('equal',adjustable='box');ax.grid(alpha=.25)
    ax.legend(loc='upper left',fontsize=8)
    fig.tight_layout();fig.savefig(out/'tag_map.png',dpi=200);plt.close(fig)
    print(f"D={x[0]:.4f} m, s={x[1]:.4f} m, y2={x[2]:+.4f} m, y3={x[3]:+.4f} m")
    for pair,values in pairs.items():
        print(f"Tag {pair[0]}-{pair[1]}: {values[0]:.4f} +/- {values[1]:.4f} m (1 sigma)")
    print(f"Updates accepted {len(accepted)}/{len(history)}; mean accepted d2={np.mean(accepted):.3f}")
    print(f"D shift {result['range_shift_m']:+.4f} m; s shift {result['travel_shift_m']:+.4f} m")
    print(f"Saved {out/'estimate.json'}, {out/'updates.csv'}, {out/'tag_map.png'}")

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--trial-dir',type=Path,
                        default=Path.home()/'phase_5_robo_master/data/trial01')
    args=parser.parse_args()
    analyze(args.trial_dir)
