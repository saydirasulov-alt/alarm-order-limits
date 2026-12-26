"""Shared style of all figures: final size (text width 5.3 in), 7 pt sans-serif, embedded TrueType fonts, muted colour-blind-safe palette (blue, rust, teal on slate text)."""
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
W = 5.457                                                   # text width of the journal template (394.36 pt), inches
BLUE, VERM, GREEN, INK, MUTED, GREY, LIGHT, GRID = '#1766a4', '#b95625', '#0a8a72', '#142631', '#475569', '#8a97a6', '#d7dfe5', '#e7edf1'
plt.rcParams.update({'font.family': 'Liberation Sans', 'font.size': 7, 'axes.labelsize': 7, 'axes.titlesize': 7, 'xtick.labelsize': 6.5, 'ytick.labelsize': 6.5, 'legend.fontsize': 6.5,
    'mathtext.fontset': 'custom', 'mathtext.rm': 'Liberation Sans', 'mathtext.it': 'Liberation Sans:italic', 'mathtext.bf': 'Liberation Sans:bold', 'mathtext.cal': 'Liberation Sans:italic',
    'axes.linewidth': 0.6, 'axes.edgecolor': INK, 'axes.labelcolor': INK, 'text.color': INK, 'xtick.color': INK, 'ytick.color': INK,
    'xtick.major.width': 0.6, 'ytick.major.width': 0.6, 'xtick.major.size': 2.5, 'ytick.major.size': 2.5, 'xtick.direction': 'out', 'ytick.direction': 'out',
    'axes.spines.top': False, 'axes.spines.right': False, 'axes.grid': True, 'axes.axisbelow': True, 'grid.color': GRID, 'grid.linewidth': 0.5,
    'lines.linewidth': 1.4, 'lines.markersize': 4.5, 'legend.frameon': False, 'legend.handlelength': 1.8, 'legend.columnspacing': 1.4,
    'pdf.fonttype': 42, 'ps.fonttype': 42, 'figure.constrained_layout.use': True, 'figure.constrained_layout.w_pad': 0.03, 'figure.constrained_layout.h_pad': 0.03, 'figure.dpi': 200})
OUT = '../paper/figs/'
def panel(ax, letter, title=''):
    """Panel label '(a)' in bold followed by a plain title, left-aligned above the axes (offsets in points, so independent of the panel width)."""
    ax.annotate(f'({letter})', (0, 1), xycoords='axes fraction', xytext=(0, 4), textcoords='offset points', fontweight='bold', fontsize=7.5, va='bottom', ha='left', annotation_clip=False)
    if title: ax.annotate(title, (0, 1), xycoords='axes fraction', xytext=(14, 4), textcoords='offset points', fontsize=7, va='bottom', ha='left', annotation_clip=False)
def save(fig, name):
    fig.savefig(OUT + name + '.pdf'); fig.savefig(OUT.replace('figs/', 'figs_600dpi/') + name + '.png', dpi=600); plt.close(fig)
