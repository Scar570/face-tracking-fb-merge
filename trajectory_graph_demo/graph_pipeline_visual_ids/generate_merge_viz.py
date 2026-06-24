import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np

# Load data
tracking = pd.read_csv('tracking.csv')
merges = pd.read_csv('candidate_tracklet_merges_v2.csv')
fwd_bwd = pd.read_csv('fwd_bwd_matches.csv')

# Get frame ranges for each forward tracklet
tracklet_ranges = tracking.groupby('track_id')['frame'].agg(['min','max']).reset_index()
tracklet_ranges.columns = ['track_id','start','end']

# Take top 3 merge candidates by final_score
top = merges.head(3).reset_index(drop=True)

fig, axes = plt.subplots(len(top), 1, figsize=(12, 4*len(top)))
if len(top)==1: axes=[axes]

for idx, row in top.iterrows():
    ax = axes[idx]
    tA, tB = int(row['tracklet_A']), int(row['tracklet_B'])
    pA, pB = int(row['parent_A']), int(row['parent_B'])
    end_A = int(row['end_frame_A'])
    start_B = int(row['start_frame_B'])
    gap = int(row['gap_frames'])
    score = row['final_score']

    # Get frame ranges
    rA = tracklet_ranges[tracklet_ranges['track_id']==tA]
    rB = tracklet_ranges[tracklet_ranges['track_id']==tB]
    
    if rA.empty or rB.empty:
        continue
    
    startA = int(rA['start'].values[0])
    endB   = int(rB['end'].values[0])

    # Get backward tracklet frame range covering these
    bwd_fwd = fwd_bwd[fwd_bwd['forward_id'].isin([tA, tB])]
    if not bwd_fwd.empty:
        bwd_start = bwd_fwd['frame'].min()
        bwd_end   = bwd_fwd['frame'].max()
        bwd_id    = bwd_fwd['backward_id'].mode()[0]
    else:
        bwd_start, bwd_end, bwd_id = startA, endB, '?'

    y_fwd    = 2.0
    y_bwd    = 1.0
    y_merged = 0.0
    h = 0.35

    # ── Forward pass (fragmented) ──
    ax.barh(y_fwd, end_A - startA, left=startA, height=h,
            color='#4878CF', label=f'Forward tracklet {tA}')
    ax.barh(y_fwd, endB - start_B, left=start_B, height=h,
            color='#7BA3E0', label=f'Forward tracklet {tB}')
    # Gap
    ax.barh(y_fwd, gap, left=end_A, height=h,
            color='#FF6B6B', alpha=0.5, label='Gap (fragmentation)')
    ax.annotate('', xy=(start_B, y_fwd), xytext=(end_A, y_fwd),
                arrowprops=dict(arrowstyle='<->', color='red', lw=1.5))
    ax.text((end_A+start_B)/2, y_fwd+0.22, f'{gap} frames',
            ha='center', fontsize=9, color='red')

    # ── Backward pass (bridging) ──
    ax.barh(y_bwd, bwd_end - bwd_start, left=bwd_start, height=h,
            color='#E07B39', alpha=0.85, label=f'Backward tracklet {bwd_id}')

    # ── Merged result ──
    ax.barh(y_merged, endB - startA, left=startA, height=h,
            color='#4DAF4A', label='Merged trajectory')

    # Labels
    ax.text(startA - 1, y_fwd, f'ID {tA}', ha='right', va='center', fontsize=9, color='#4878CF', fontweight='bold')
    ax.text(start_B - 1, y_fwd, f'ID {tB}', ha='right', va='center', fontsize=9, color='#7BA3E0', fontweight='bold')
    ax.text(bwd_start - 1, y_bwd, f'BWD {bwd_id}', ha='right', va='center', fontsize=9, color='#E07B39', fontweight='bold')
    ax.text(startA - 1, y_merged, f'ID {tA}', ha='right', va='center', fontsize=9, color='#4DAF4A', fontweight='bold')

    ax.set_yticks([y_merged, y_bwd, y_fwd])
    ax.set_yticklabels(['Merged', 'Backward pass', 'Forward pass'], fontsize=10)
    ax.set_xlabel('Frame Number', fontsize=10)
    ax.set_title(f'Merge Event: Tracklet {tA} → {tB}  |  Gap={gap} frames  |  Score={score:.3f}', fontsize=11, fontweight='bold')
    ax.set_xlim(max(0, startA-10), endB+10)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.grid(axis='x', linestyle='--', alpha=0.4)

plt.tight_layout(pad=2.0)
plt.savefig('merge_events.png', dpi=150, bbox_inches='tight', facecolor='white')
print("Saved merge_events.png")
