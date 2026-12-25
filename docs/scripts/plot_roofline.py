#!/usr/bin/env python3
"""
Generate CoDATA roofline plot (GPU HBM + shared, CPU DDR + L3).
Reads roofline_codata CSV or uses default model if --csv not given.
Output: docs/images/roofline_codata.png
Requires: matplotlib (pip install matplotlib), numpy (optional for CSV).
Falls back to ASCII description if matplotlib unavailable.
"""
import argparse
import os
import sys
import math
import csv

def parse_args():
    p = argparse.ArgumentParser(description="CoDATA roofline plot")
    p.add_argument("--csv", type=str, default=None, help="Input CSV from roofline_codata")
    p.add_argument("--out", type=str, default="docs/images/roofline_codata.png", help="Output PNG")
    p.add_argument("--no_show", action="store_true", help="Do not call plt.show()")
    return p.parse_args()

def generate_plot(csv_path, out_path):
    try:
        import matplotlib.pyplot as plt
        import matplotlib as mpl
        mpl.rcParams.update({'font.size': 9, 'figure.dpi': 150})
    except ImportError as e:
        print(f"matplotlib not available ({e}); writing placeholder and ASCII fallback")
        os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
        # Write placeholder description
        with open(out_path+".txt","w") as f:
            f.write("Placeholder: install matplotlib to generate roofline PNG\n")
            f.write(f"Would plot GPU HBM 1.5 TB/s and shared 19.4 TB/s ceilings, A100 19.5 TFLOPS peak\n")
            f.write(f"Naive POP 0.26 F/B -> 404 GF, CoDATA 2.08 F/B -> 5518 GF (28.3% peak)\n")
        print(f"Wrote placeholder description to {out_path}.txt")
        return False

    # Hardware
    peak_a100 = 19500  # GFLOPS
    bw_hbm = 1555      # GB/s
    bw_shared = 19400  # GB/s
    peak_epyc = 2000
    bw_ddr = 204.8
    bw_l3 = 1500

    # Intensities to plot
    import numpy as np
    I = np.logspace(-2, 2, 400)  # 0.01 to 100 F/B
    roof_hbm = np.minimum(peak_a100, I * bw_hbm)
    roof_shared = np.minimum(peak_a100, I * bw_shared)
    roof_ddr = np.minimum(peak_epyc, I * bw_ddr)
    roof_l3 = np.minimum(peak_epyc, I * bw_l3)

    # Points: naive and CoDATA
    I_naive = 0.26
    I_codata = 2.08
    G_naive = I_naive * bw_hbm  # 404 GF
    G_codata_hbm = I_codata * bw_hbm  # 3234 GF
    G_codata_shared = 0.283 * peak_a100  # 5518 GF (paper)

    # Read CSV if provided to overlay measured points
    csv_points = []
    if csv_path and os.path.exists(csv_path):
        with open(csv_path) as f:
            r = csv.DictReader(f)
            for row in r:
                try:
                    csv_points.append((
                        float(row.get("intensity_naive", I_naive)),
                        float(row.get("gflops_naive", G_naive)),
                        float(row.get("intensity_codata", I_codata)),
                        float(row.get("gflops_codata", G_codata_shared)),
                        row.get("field","tornado")+" "+row.get("integrator","RK4")
                    ))
                except: pass
        print(f"Loaded {len(csv_points)} rows from {csv_path}")

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    # --- GPU subplot ---
    ax = axes[0]
    ax.loglog(I, roof_hbm, 'k-', lw=1.8, label=f'HBM 1.55 TB/s')
    ax.loglog(I, roof_shared, 'k--', lw=1.2, label=f'Shared 19.4 TB/s')
    ax.axhline(peak_a100, color='k', lw=1, ls=':', label=f'Peak {peak_a100/1000:.1f} TF')
    # Ridge
    ridge = peak_a100 / bw_hbm
    ax.axvline(ridge, color='gray', lw=0.8, ls=':', alpha=0.7)
    ax.text(ridge*1.1, peak_a100*0.6, f'ridge {ridge:.1f} F/B', rotation=90, fontsize=7, color='gray')

    # Points
    ax.scatter([I_naive], [G_naive], c='red', s=80, marker='o', edgecolors='k', zorder=5, label='Naive POP')
    ax.scatter([I_codata], [G_codata_shared], c='blue', s=80, marker='s', edgecolors='k', zorder=5, label='CoDATA')
    # Also show HBM-only CoDATA
    ax.scatter([I_codata], [G_codata_hbm], c='blue', s=40, marker='^', alpha=0.6, edgecolors='k', label='CoDATA (HBM)')

    # CSV overlays
    for ina, gna, ico, gco, lab in csv_points:
        ax.scatter([ina], [gna], c='red', s=18, alpha=0.5, marker='x')
        ax.scatter([ico], [gco], c='blue', s=18, alpha=0.5, marker='+')

    # Annotations
    ax.annotate(f'Naive\n{I_naive:.2f} F/B\n{G_naive:.0f} GF\n2.09% peak', xy=(I_naive, G_naive),
                xytext=(0.04, 120), fontsize=7, color='red',
                arrowprops=dict(arrowstyle='->', color='red', lw=0.8))
    ax.annotate(f'CoDATA\n{I_codata:.2f} F/B\n{G_codata_shared:.0f} GF\n28.3% peak', xy=(I_codata, G_codata_shared),
                xytext=(8, 8000), fontsize=7, color='blue',
                arrowprops=dict(arrowstyle='->', color='blue', lw=0.8))
    # Arrow showing movement
    ax.annotate('', xy=(I_codata, G_codata_shared), xycoords='data',
                xytext=(I_naive, G_naive), textcoords='data',
                arrowprops=dict(arrowstyle='->', color='green', lw=1.5, ls='--'))

    ax.set_xlim(0.01, 100)
    ax.set_ylim(1, 30000)
    ax.set_xlabel('Operational Intensity (FLOP / Byte)')
    ax.set_ylabel('Performance (GFLOP/s)')
    ax.set_title('GPU Roofline — A100 19.5 TFLOPS, 1.55 TB/s HBM')
    ax.legend(fontsize=7, loc='upper left')
    ax.grid(True, which='both', ls=':', alpha=0.4)
    # Memory vs compute regions
    ax.text(0.05, 8, 'Memory-bound', fontsize=8, style='italic', color='gray')
    ax.text(30, 8, 'Compute-bound', fontsize=8, style='italic', color='gray')

    # --- CPU subplot ---
    ax = axes[1]
    ax.loglog(I, roof_ddr, 'k-', lw=1.8, label=f'DDR 205 GB/s')
    ax.loglog(I, roof_l3, 'k--', lw=1.2, label=f'L3 1.5 TB/s')
    ax.axhline(peak_epyc, color='k', lw=1, ls=':', label=f'Peak {peak_epyc/1000:.1f} TF')
    ridge_ddr = peak_epyc / bw_ddr
    ridge_l3 = peak_epyc / bw_l3
    ax.axvline(ridge_ddr, color='gray', lw=0.8, ls=':', alpha=0.7)
    ax.axvline(ridge_l3, color='gray', lw=0.8, ls=':', alpha=0.5)
    ax.text(ridge_ddr*1.1, peak_epyc*0.6, f'DDR ridge {ridge_ddr:.1f}', rotation=90, fontsize=7, color='gray')
    ax.text(ridge_l3*0.7, peak_epyc*0.5, f'L3 ridge {ridge_l3:.1f}', rotation=90, fontsize=7, color='gray')
    # CPU points
    G_naive_cpu_ddr = I_naive * bw_ddr
    G_codata_cpu_l3 = min(peak_epyc, I_codata * bw_l3) * 0.35
    if G_codata_cpu_l3 < I_codata*bw_ddr: G_codata_cpu_l3 = I_codata*bw_ddr
    ax.scatter([I_naive], [G_naive_cpu_ddr], c='red', s=80, marker='o', edgecolors='k', zorder=5)
    ax.scatter([I_codata], [min(peak_epyc, I_codata*bw_l3)], c='blue', s=80, marker='s', edgecolors='k', alpha=0.6, zorder=5)
    ax.scatter([I_codata], [G_codata_cpu_l3], c='blue', s=80, marker='D', edgecolors='k', zorder=5, label='CoDATA L3 eff.')
    ax.annotate(f'Naive DDR\n{G_naive_cpu_ddr:.0f} GF', xy=(I_naive, G_naive_cpu_ddr),
                xytext=(0.04, 300), fontsize=7, color='red',
                arrowprops=dict(arrowstyle='->', color='red', lw=0.8))
    ax.annotate(f'CoDATA L3\n{G_codata_cpu_l3:.0f} GF (~35% pk)', xy=(I_codata, G_codata_cpu_l3),
                xytext=(8, 900), fontsize=7, color='blue',
                arrowprops=dict(arrowstyle='->', color='blue', lw=0.8))
    ax.annotate('', xy=(I_codata, G_codata_cpu_l3), xycoords='data',
                xytext=(I_naive, G_naive_cpu_ddr), textcoords='data',
                arrowprops=dict(arrowstyle='->', color='green', lw=1.5, ls='--'))
    ax.set_xlim(0.01, 100)
    ax.set_ylim(1, 30000)
    ax.set_xlabel('Operational Intensity (FLOP / Byte)')
    ax.set_ylabel('Performance (GFLOP/s)')
    ax.set_title('CPU Roofline — EPYC 2 TFLOPS, 205 GB/s DDR')
    ax.legend(fontsize=7, loc='upper left')
    ax.grid(True, which='both', ls=':', alpha=0.4)
    ax.text(0.05, 8, 'Memory-bound', fontsize=8, style='italic', color='gray')
    ax.text(30, 8, 'Compute-bound', fontsize=8, style='italic', color='gray')

    fig.suptitle('CoDATA Roofline: Naive POP (0.26 F/B) → CoDATA (2.08 F/B), 8× intensity, 2.09% → 28.3% peak', fontsize=10, fontweight='bold')
    fig.tight_layout(rect=[0,0,1,0.94])
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    fig.savefig(out_path, bbox_inches='tight')
    print(f"Wrote {out_path}")
    if not args.no_show:
        try: plt.show(block=False); plt.pause(0.5)
        except: pass
    return True

if __name__ == "__main__":
    args = parse_args()
    ok = generate_plot(args.csv, args.out)
    sys.exit(0 if ok is not None else 1)
