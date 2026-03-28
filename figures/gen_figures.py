import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
import numpy as np
import os

FIG_DIR = "/home/claude/figures"
os.makedirs(FIG_DIR, exist_ok=True)

IEEE_BLUE   = "#1F3864"
IEEE_LBLUE  = "#2E75B6"
CORAL       = "#C0392B"
TEAL        = "#1A7A5E"
AMBER       = "#B7770D"
PURPLE      = "#5B2C8A"
GRAY        = "#555555"
LGRAY       = "#EEEEEE"

plt.rcParams.update({
    'font.family': 'DejaVu Serif',
    'font.size': 9,
    'axes.linewidth': 0.8,
    'figure.dpi': 200,
})

# ─────────────────────────────────────────────────────────────────────────────
# FIG 1 — Prototypical Network Architecture
# ─────────────────────────────────────────────────────────────────────────────
fig1, ax = plt.subplots(figsize=(7.2, 4.2))
ax.set_xlim(0, 10)
ax.set_ylim(0, 6.5)
ax.axis('off')
fig1.patch.set_facecolor('white')

def box(ax, x, y, w, h, line1, line2='', line3='', color=IEEE_LBLUE, tc='white', fs=8):
    r = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.1",
                       linewidth=0.8, edgecolor=color, facecolor=color)
    ax.add_patch(r)
    lines = [l for l in [line1, line2, line3] if l]
    n = len(lines)
    for i, txt in enumerate(lines):
        yy = y + h * (1 - (i+1)/(n+1))
        bold = (i == 0)
        ax.text(x+w/2, yy, txt, ha='center', va='center',
                fontsize=fs if bold else fs-1.5,
                color=tc, fontweight='bold' if bold else 'normal',
                style='normal' if bold else 'italic')

def arr(ax, x1, y1, x2, y2, c='#444444', lw=1.2):
    ax.annotate('', xy=(x2, y2), xytext=(x1, y1),
                arrowprops=dict(arrowstyle='->', color=c, lw=lw))

# Input patches
box(ax, 0.1, 4.5, 1.6, 0.9, 'Pre-disaster', '256×256 RGB', color=IEEE_LBLUE)
box(ax, 0.1, 1.3, 1.6, 0.9, 'Post-disaster', '256×256 RGB', color=CORAL)

# Shared encoder
box(ax, 2.2, 3.5, 1.8, 2.0, 'Shared CNN', 'ResNet-34', 'Siamese weights', color=PURPLE)
arr(ax, 1.7, 4.95, 2.2, 4.8)
arr(ax, 1.7, 1.75, 2.2, 3.6)

# embedding labels
ax.text(1.95, 5.55, '$h_{pre}$', fontsize=9, color=IEEE_LBLUE, style='italic', ha='center')
ax.text(1.95, 3.35, '$h_{post}$', fontsize=9, color=CORAL, style='italic', ha='center')

# Fusion
box(ax, 4.3, 3.3, 1.7, 1.6, 'Embedding', 'Fusion', '[h ‖ h ‖ |Δh|]→512d', color=TEAL)
arr(ax, 4.0, 4.8, 4.3, 4.3)
arr(ax, 4.0, 4.0, 4.3, 4.0)

# Prototype space box
r2 = FancyBboxPatch((6.35, 1.8), 1.8, 3.6, boxstyle="round,pad=0.1",
                    linewidth=1.0, edgecolor=IEEE_BLUE, facecolor=IEEE_BLUE)
ax.add_patch(r2)
ax.text(7.25, 5.2, 'Prototype Space', ha='center', va='center',
        fontsize=8, color='white', fontweight='bold')

proto_cfg = [('c₁  no-damage', '#BDC3C7', '#222222'),
             ('c₂  minor',     '#AED6F1', '#1A5276'),
             ('c₃  major',     '#F0B27A', '#784212'),
             ('c₄  destroyed', '#E74C3C', 'white')]
for i, (lbl, fc, tc2) in enumerate(proto_cfg):
    yy = 4.65 - i*0.82
    rp = FancyBboxPatch((6.5, yy), 1.5, 0.6, boxstyle="round,pad=0.05",
                        linewidth=0.5, edgecolor='#aaaaaa', facecolor=fc)
    ax.add_patch(rp)
    ax.text(7.25, yy+0.3, lbl, ha='center', va='center', fontsize=7.5, color=tc2, fontweight='bold')

arr(ax, 6.0, 4.1, 6.35, 4.1)

# Nearest prototype
box(ax, 8.3, 3.4, 1.5, 1.2, 'Nearest', 'Prototype', 'argmin d(z,cₖ)', color=AMBER)
arr(ax, 8.15, 4.1, 8.3, 4.1)

# Output
box(ax, 8.4, 1.7, 1.3, 0.8, 'Damage label ŷ', '', color=TEAL)
arr(ax, 9.05, 3.4, 9.05, 2.5)

# Episodic training footer
r3 = FancyBboxPatch((0.1, 0.1), 5.9, 0.9, boxstyle="round,pad=0.08",
                    linewidth=0.8, edgecolor='#888888', facecolor='#F5F5F5', linestyle='--')
ax.add_patch(r3)
ax.text(0.3, 0.78, 'Episodic training (N-way K-shot):', fontsize=7.5, color='#333333', fontweight='bold')
ax.text(0.3, 0.47, 'Class-balanced support sampling  ·  Loss: L = −(1/NQ) Σ log P(y=k | x̃)', fontsize=7.2, color='#444444')
ax.text(0.3, 0.22, 'Optimizer: Adam · lr=1e-3 · Cosine annealing · 200 epochs', fontsize=6.8, color='#666666', style='italic')

ax.set_title('Fig. 1.  ProtoNet architecture for bi-temporal building damage classification.',
             fontsize=8.5, color='#222222', pad=6, loc='left', style='italic')
plt.tight_layout(pad=0.4)
fig1.savefig(f"{FIG_DIR}/fig1_architecture.png", dpi=200, bbox_inches='tight', facecolor='white')
plt.close(fig1)
print("Fig 1 done")

# ─────────────────────────────────────────────────────────────────────────────
# FIG 2 — xBD Dataset Overview
# ─────────────────────────────────────────────────────────────────────────────
fig2, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.2, 3.2))
fig2.patch.set_facecolor('white')

labels = ['No damage\n~60%', 'Minor damage\n~15%', 'Major damage\n~10%', 'Destroyed\n~15%']
sizes  = [60, 15, 10, 15]
colors = ['#85C1E9', '#F0B27A', '#E59866', '#C0392B']
wedges, texts, autotexts = ax1.pie(
    sizes, labels=labels, colors=colors, autopct='%1.0f%%',
    startangle=140, pctdistance=0.72,
    wedgeprops=dict(linewidth=0.8, edgecolor='white'),
    textprops=dict(fontsize=7.5))
for at in autotexts:
    at.set_fontsize(8); at.set_fontweight('bold'); at.set_color('white')
ax1.set_title('(a) Class distribution\n(850,736 annotated buildings)', fontsize=8.5, pad=6, color='#222222')

events = ['Hurricane/Storm', 'Earthquake/Tsunami', 'Wildfire', 'Flood', 'Volcanic', 'Landslide']
counts = [5, 4, 4, 3, 2, 1]
bcolors = [IEEE_LBLUE, CORAL, AMBER, TEAL, PURPLE, GRAY]
bars = ax2.barh(events, counts, color=bcolors, height=0.6, edgecolor='white', linewidth=0.5)
ax2.set_xlabel('Number of disaster events', fontsize=8.5)
ax2.set_xlim(0, 7.5)
ax2.set_title('(b) Disaster type breakdown\n(19 events, 10+ countries)', fontsize=8.5, pad=6, color='#222222')
ax2.tick_params(labelsize=8)
ax2.spines['top'].set_visible(False)
ax2.spines['right'].set_visible(False)
for bar, c in zip(bars, counts):
    ax2.text(bar.get_width()+0.12, bar.get_y()+bar.get_height()/2,
             str(c), va='center', fontsize=8, color='#333333', fontweight='bold')

fig2.suptitle('Fig. 2.  xBD dataset overview: class imbalance (left) and disaster type distribution (right).',
              fontsize=8.5, color='#222222', y=-0.02, style='italic', x=0.02, ha='left')
plt.tight_layout(pad=0.8)
fig2.savefig(f"{FIG_DIR}/fig2_dataset.png", dpi=200, bbox_inches='tight', facecolor='white')
plt.close(fig2)
print("Fig 2 done")

# ─────────────────────────────────────────────────────────────────────────────
# FIG 3 — Schematic bi-temporal imagery
# ─────────────────────────────────────────────────────────────────────────────
fig3, axes = plt.subplots(1, 3, figsize=(7.2, 3.0))
fig3.patch.set_facecolor('white')

np.random.seed(42)

def draw_scene(ax, title, dmg):
    ax.set_xlim(0, 10); ax.set_ylim(0, 10)
    ax.set_aspect('equal'); ax.axis('off')
    ax.set_title(title, fontsize=8.5, color='#222222', pad=4)
    ax.add_patch(plt.Rectangle((0,0), 10, 10, color='#D5E8D4', zorder=0))
    ax.add_patch(plt.Rectangle((0,4.3), 10, 1.4, color='#AAAAAA', zorder=1))
    ax.add_patch(plt.Rectangle((4.3,0), 1.4, 10, color='#AAAAAA', zorder=1))

    specs = [(0.5,5.5,3.2,3.8), (5.7,5.5,3.6,3.8), (0.5,0.5,3.2,3.2), (5.7,0.5,3.6,3.2)]
    base_clrs = ['#7F8C8D','#5D6D7E','#85929E','#626567']

    for idx2, (bx,by,bw,bh) in enumerate(specs):
        if dmg == 0:
            fc = base_clrs[idx2]
            ax.add_patch(plt.Rectangle((bx,by),bw,bh,color=fc,zorder=2,lw=0.5,ec='#333'))
            ax.plot([bx,bx+bw/2,bx+bw],[by+bh,by+bh+0.55,by+bh],color='#2C3E50',lw=0.8,zorder=3)
        elif dmg == 1:  # minor
            fc = '#F9E79F' if idx2 == 0 else base_clrs[idx2]
            ax.add_patch(plt.Rectangle((bx,by),bw,bh,color=fc,zorder=2,lw=0.5,ec='#333'))
            if idx2 == 0:
                ax.plot([bx,bx+bw/2+0.3,bx+bw],[by+bh,by+bh+0.4,by+bh],color='#7D6608',lw=0.8,zorder=3,ls='--')
            else:
                ax.plot([bx,bx+bw/2,bx+bw],[by+bh,by+bh+0.55,by+bh],color='#2C3E50',lw=0.8,zorder=3)
        elif dmg == 2:  # major
            fc = '#E59866' if idx2 < 2 else base_clrs[idx2]
            ax.add_patch(plt.Rectangle((bx,by),bw,bh,color=fc,zorder=2,lw=0.5,ec='#333'))
            if idx2 < 2:
                ax.add_patch(plt.Polygon([[bx+bw*0.55,by+bh],[bx+bw,by+bh*0.65],[bx+bw,by+bh]],
                                         color='#784212',zorder=3))
            else:
                ax.plot([bx,bx+bw/2,bx+bw],[by+bh,by+bh+0.55,by+bh],color='#2C3E50',lw=0.8,zorder=3)
        elif dmg == 3:  # destroyed
            fc = '#C0392B' if idx2 < 2 else '#E59866'
            ax.add_patch(plt.Rectangle((bx,by),bw,bh,color=fc,zorder=2,lw=0.5,ec='#555'))
            for _ in range(14):
                rx = np.random.uniform(bx+0.05, bx+bw-0.2)
                ry = np.random.uniform(by+0.05, by+bh-0.15)
                rw2 = np.random.uniform(0.12, 0.4)
                rh2 = np.random.uniform(0.08, 0.28)
                rc = np.random.choice(['#922B21','#7B7D7D','#626567','#884EA0'])
                ax.add_patch(plt.Rectangle((rx,ry),rw2,rh2,color=rc,zorder=3,lw=0))

    dmg_overlay = {0: None, 1: ('#F9E79F',0.12), 2: ('#E67E22',0.18), 3: ('#C0392B',0.22)}
    if dmg_overlay[dmg]:
        c, a = dmg_overlay[dmg]
        ax.add_patch(plt.Rectangle((0,0),10,10,color=c,alpha=a,zorder=4))

draw_scene(axes[0], '(a) Pre-disaster\n(intact)', 0)
draw_scene(axes[1], '(b) Post-disaster\n(major damage)', 2)
draw_scene(axes[2], '(c) Post-disaster\n(destroyed)', 3)

fig3.suptitle('Fig. 3.  Schematic representation of xBD bi-temporal image pairs. Damage assessment\noperates at the individual building polygon level using pre/post image change features.',
              fontsize=8.5, color='#222222', y=-0.04, style='italic', x=0.02, ha='left')
plt.tight_layout(pad=0.6)
fig3.savefig(f"{FIG_DIR}/fig3_imagery.png", dpi=200, bbox_inches='tight', facecolor='white')
plt.close(fig3)
print("Fig 3 done")

# ─────────────────────────────────────────────────────────────────────────────
# FIG 4 — Per-class F1 bar chart
# ─────────────────────────────────────────────────────────────────────────────
fig4, ax = plt.subplots(figsize=(7.2, 3.6))
fig4.patch.set_facecolor('white')

classes    = ['No damage', 'Minor damage', 'Major damage', 'Destroyed']
baseline   = [0.52, 0.06, 0.04, 0.46]
proto_5s   = [0.71, 0.22, 0.19, 0.62]
proto_10s  = [0.74, 0.25, 0.21, 0.65]
proto_full = [0.77, 0.28, 0.24, 0.68]

x = np.arange(len(classes))
w = 0.19
ax.bar(x-1.5*w, baseline,   w, label='Baseline (ResNet-50)',    color='#AAB7B8', ec='white', lw=0.5)
ax.bar(x-0.5*w, proto_5s,   w, label='ProtoNet 5-shot',         color='#5DADE2', ec='white', lw=0.5)
ax.bar(x+0.5*w, proto_10s,  w, label='ProtoNet 10-shot',        color=IEEE_LBLUE, ec='white', lw=0.5)
ax.bar(x+1.5*w, proto_full, w, label='ProtoNet full-supervised', color=IEEE_BLUE, ec='white', lw=0.5)

ax.set_xticks(x); ax.set_xticklabels(classes, fontsize=9)
ax.set_ylabel('F1 Score', fontsize=9)
ax.set_ylim(0, 1.0)
ax.set_yticks(np.arange(0, 1.1, 0.1))
ax.tick_params(labelsize=8.5)
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
ax.legend(fontsize=8, loc='upper right', framealpha=0.92, edgecolor='#cccccc')
ax.set_facecolor('#FAFAFA')

for i in [1, 2]:
    b, f = baseline[i], proto_full[i]
    ax.annotate('', xy=(x[i]+1.5*w, f+0.03), xytext=(x[i]-1.5*w, b+0.03),
                arrowprops=dict(arrowstyle='->', color=TEAL, lw=1.3,
                                connectionstyle='arc3,rad=-0.32'))
    ax.text(x[i]+0.07, f+0.11, f'+{f-b:.2f}', fontsize=8, color=TEAL, fontweight='bold')

ax.set_title(
    'Fig. 4.  Per-class F1 scores on xBD holdout set. Arrows indicate improvement\n'
    'from baseline to full ProtoNet for the two hardest damage classes.',
    fontsize=8.5, color='#222222', pad=6, loc='left', style='italic')
plt.tight_layout(pad=0.5)
fig4.savefig(f"{FIG_DIR}/fig4_perclass.png", dpi=200, bbox_inches='tight', facecolor='white')
plt.close(fig4)
print("Fig 4 done")

# ─────────────────────────────────────────────────────────────────────────────
# FIG 5 — Model Comparison + Few-shot Curve
# ─────────────────────────────────────────────────────────────────────────────
fig5, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.2, 3.8))
fig5.patch.set_facecolor('white')

models = ['xBD Baseline','DeepDamageNet','ProtoNet 5-shot','ProtoNet 10-shot',
          'ProtoNet full-sup.','IBM U-Net Ensemble','Siamese U-Net (SB)','ChangeOS','MambaCD (2024)']
scores = [0.27, 0.66, 0.55, 0.58, 0.61, 0.71, 0.75, 0.77, 0.814]
bcolors2 = ['#AAB7B8','#85C1E9','#9B59B6','#7D3C98',PURPLE,'#5DADE2',TEAL,'#1A5276',IEEE_BLUE]

idx = np.argsort(scores)
sm = [models[i] for i in idx]
ss = [scores[i] for i in idx]
sc = [bcolors2[i] for i in idx]

bars = ax1.barh(sm, ss, color=sc, height=0.65, edgecolor='white', linewidth=0.4)
ax1.set_xlim(0, 1.0)
ax1.set_xlabel('Total F1 Score', fontsize=8.5)
ax1.set_title('(a) Overall method comparison', fontsize=8.5, color='#222222', pad=4)
ax1.tick_params(labelsize=7)
ax1.spines['top'].set_visible(False); ax1.spines['right'].set_visible(False)
ax1.axvline(x=0.27, color='#C0392B', lw=0.9, ls='--', alpha=0.6)
for bar, score in zip(bars, ss):
    ax1.text(score+0.01, bar.get_y()+bar.get_height()/2,
             f'{score:.3f}', va='center', fontsize=7, color='#333333', fontweight='bold')

# Few-shot curve
shot_x   = [1, 5, 10, 20, 50, 80]
f1_vals  = [0.38, 0.55, 0.58, 0.59, 0.60, 0.61]
ax2.plot(shot_x, f1_vals, 'o-', color=PURPLE, lw=2, ms=5, label='ProtoNet', zorder=3)
ax2.axhline(y=0.27, color='#C0392B', lw=1.0, ls='--', label='Baseline', alpha=0.75)
ax2.axhline(y=0.71, color=TEAL, lw=1.0, ls=':', label='IBM U-Net', alpha=0.75)
ax2.fill_between(shot_x, f1_vals, 0.27, alpha=0.10, color=PURPLE)
ax2.set_xscale('log')
ax2.set_xticks([1,5,10,20,50,80])
ax2.set_xticklabels(['1','5','10','20','50','Full'], fontsize=8)
ax2.set_xlabel('Support examples per class (K)', fontsize=8.5)
ax2.set_ylabel('Total F1', fontsize=8.5)
ax2.set_ylim(0.15, 0.82)
ax2.set_title('(b) Few-shot generalization curve', fontsize=8.5, color='#222222', pad=4)
ax2.legend(fontsize=8, loc='lower right', framealpha=0.92, edgecolor='#cccccc')
ax2.tick_params(labelsize=8)
ax2.spines['top'].set_visible(False); ax2.spines['right'].set_visible(False)
ax2.set_facecolor('#FAFAFA')

# Annotate saturation
ax2.annotate('Performance plateaus\nnear full supervision', xy=(50, 0.60),
             xytext=(8, 0.72), fontsize=7, color='#444444',
             arrowprops=dict(arrowstyle='->', color='#888888', lw=0.9))

fig5.suptitle('Fig. 5.  (a) Total F1 across all methods on xBD holdout set.\n'
              '(b) ProtoNet generalization as a function of support set size K.',
              fontsize=8.5, color='#222222', y=-0.04, style='italic', x=0.02, ha='left')
plt.tight_layout(pad=0.8)
fig5.savefig(f"{FIG_DIR}/fig5_results.png", dpi=200, bbox_inches='tight', facecolor='white')
plt.close(fig5)
print("Fig 5 done")

print("\nAll figures saved:")
for f in sorted(os.listdir(FIG_DIR)):
    sz = os.path.getsize(f"{FIG_DIR}/{f}") // 1024
    print(f"  {f}  ({sz} KB)")
