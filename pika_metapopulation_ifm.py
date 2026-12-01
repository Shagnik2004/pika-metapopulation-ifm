"""Incidence Function Model (IFM) simulation of a 76-patch pika metapopulation (Bodie network).

Interactive matplotlib app: sliders for sigma, alpha, x and years, plus five virtual experiments.
Run with:  python pika_metapopulation_ifm.py   (needs a GUI backend such as Tk or Qt)
"""

import matplotlib
# Force an interactive GUI backend if running in an IDE that defaults to static inline plots
for backend in ["TkAgg", "Qt5Agg", "QtAgg", "MacOSX"]:
    try:
        matplotlib.use(backend, force=True)
        break
    except Exception:
        continue

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.widgets import Slider, RadioButtons, CheckButtons, Button
import matplotlib.patches as mpatches


# 1. 76-PATCH BODIE NETWORK (FIG. 1 & TABLE 1)

rng_init = np.random.default_rng(42)

# Northern Network (36 patches: Patch 1 is giant patch, Patches 2 & 4 are hubs)
north_coords = [
    [1200, 3150],  # Index 0: PATCH 1 (K ~ 50)
    [1950, 3320],  # Index 1: PATCH 2
    [1700, 2820],  # Index 2: PATCH 4
    [920, 3680], [1030, 3440], [1390, 3010], [1760, 3110],
    [2130, 3300], [2100, 3110], [1420, 3550], [1290, 3530],
    [980, 2850], [1040, 2690], [1880, 2810], [1980, 2620],
    [2440, 2750], [2680, 2810], [2360, 4180], [2440, 4050]
]
for _ in range(36 - len(north_coords)):
    north_coords.append([rng_init.uniform(900, 2750), rng_init.uniform(2600, 3750)])

north_areas = np.zeros(36)
north_areas[0] = 1.38
north_areas[1] = 0.34
north_areas[2] = 0.30
north_areas[3:15] = rng_init.uniform(0.08, 0.22, size=12)
north_areas[15:] = rng_init.uniform(0.022, 0.075, size=21)

# Middle Network (16 small stepping-stone patches)
middle_coords = [
    [1020, 2480], [1090, 2330], [830, 2290], [780, 2370],
    [950, 2320], [1000, 2270], [880, 2190], [700, 2130],
    [1000, 2060], [1140, 2130], [800, 1870], [1180, 1920],
    [1390, 1980], [1350, 1800], [1460, 1820], [1600, 1820]
]
middle_areas = rng_init.uniform(0.018, 0.052, size=16)
middle_areas[1] = 0.085

# Southern Network (24 patches: Patch 3 is hub)
south_coords = [
    [520, 1530],   # Index 52: PATCH 3
    [1010, 1610], [920, 1430], [970, 1370], [330, 1390], [210, 1510],
    [270, 1310], [250, 1190], [290, 1110], [410, 1020],
    [430, 860], [560, 920], [250, 730], [210, 920],
    [860, 1140], [115, 125]
]
for _ in range(24 - len(south_coords)):
    south_coords.append([rng_init.uniform(150, 950), rng_init.uniform(850, 1600)])

south_areas = np.zeros(24)
south_areas[0] = 0.32
south_areas[1] = 0.30
south_areas[2:10] = rng_init.uniform(0.065, 0.14, size=8)
south_areas[10:] = rng_init.uniform(0.020, 0.055, size=14)

COORDS_M = np.vstack([north_coords, middle_coords, south_coords])
COORDS_KM = COORDS_M / 1000.0
AREAS = np.concatenate([north_areas, middle_areas, south_areas])
REGIONS = np.array([0]*36 + [1]*16 + [2]*24)

INIT_OCC = np.zeros(76, dtype=float)
INIT_OCC[np.argsort(-north_areas)[:30]] = 1.0
INIT_OCC[36 + np.argsort(-middle_areas)[:2]] = 1.0
INIT_OCC[52 + np.argsort(-south_areas)[:13]] = 1.0

DIFF = COORDS_KM[:, np.newaxis, :] - COORDS_KM[np.newaxis, :, :]
DIST_KM = np.sqrt(np.sum(DIFF**2, axis=-1))
HUB_INDICES = {1: 0, 2: 1, 3: 52, 4: 2}


# 2. Simulation
def run_ifm_simulation(sigma, alpha, x_param, years, rescue_effect, scenario, n_replicates=5):
    rng = np.random.default_rng()
    n_patches = len(AREAS)
    A0, b_param, y_param = 0.015, 0.74, 1.50
    e_param = A0 ** x_param

    active_mask = np.ones(n_patches, dtype=bool)
    isolated_mode = False

    if "2. Isolated" in scenario:
        isolated_mode = True
    elif "3. Remove Patch 1" in scenario:
        active_mask[HUB_INDICES[1]] = False
    elif "4. Remove Middle" in scenario:
        active_mask[REGIONS == 1] = False
    elif "5. Remove Top 4" in scenario:
        for h_idx in HUB_INDICES.values():
            active_mask[h_idx] = False

    disp_kernel = np.exp(-alpha * DIST_KM)
    np.fill_diagonal(disp_kernel, 0.0)
    if isolated_mode:
        disp_kernel *= (REGIONS[:, np.newaxis] == REGIONS[np.newaxis, :])

    p_north = np.zeros((n_replicates, years))
    p_middle = np.zeros((n_replicates, years))
    p_south = np.zeros((n_replicates, years))
    patch_occ_freq = np.zeros(n_patches)

    north_mask = (REGIONS == 0) & active_mask
    middle_mask = (REGIONS == 1) & active_mask
    south_mask = (REGIONS == 2) & active_mask

    n_north = max(1, np.sum(north_mask))
    n_middle = max(1, np.sum(middle_mask))
    n_south = max(1, np.sum(south_mask))

    for rep in range(n_replicates):
        occ = INIT_OCC.copy() * active_mask
        for t in range(years):
            p_north[rep, t] = np.sum(occ[north_mask]) / n_north
            p_middle[rep, t] = np.sum(occ[middle_mask]) / n_middle if np.any(middle_mask) else 0.0
            p_south[rep, t] = np.sum(occ[south_mask]) / n_south
            patch_occ_freq += occ

            if sigma > 0.0:
                area_mult = 10.0 ** min(0.0, rng.normal(0.0, sigma))
            else:
                area_mult = 1.0

            eff_areas = AREAS * area_mult
            source_weights = occ * (eff_areas ** b_param) * active_mask
            S = disp_kernel @ source_weights
            S2 = S ** 2
            C = S2 / (S2 + y_param ** 2)

            E = np.ones(n_patches)
            valid = active_mask & (eff_areas > 0)
            E[valid] = np.minimum(1.0, e_param / (eff_areas[valid] ** x_param))
            E_eff = (1.0 - C) * E if rescue_effect else E

            rand_draws = rng.random(n_patches)
            survive = (occ == 1.0) & (rand_draws >= E_eff)
            colonize = (occ == 0.0) & (rand_draws < C)
            occ = np.where(survive | colonize, 1.0, 0.0) * active_mask

    patch_occ_freq /= (n_replicates * years)
    return p_north, p_middle, p_south, patch_occ_freq, active_mask


# 3. PLots and Figs

fig = plt.figure(figsize=(15, 8.8))
plt.subplots_adjust(left=0.05, right=0.98, top=0.92, bottom=0.28, wspace=0.24, hspace=0.38)

ax_map = fig.add_subplot(1, 3, 1)
ax_north = fig.add_subplot(3, 3, 2)
ax_middle = fig.add_subplot(3, 3, 5)
ax_south = fig.add_subplot(3, 3, 8)
ax_hist = fig.add_subplot(1, 3, 3)

ax_color = "#f4f6f9"
ax_sigma = plt.axes([0.09, 0.17, 0.24, 0.025], facecolor=ax_color)
ax_alpha = plt.axes([0.09, 0.13, 0.24, 0.025], facecolor=ax_color)
ax_x     = plt.axes([0.09, 0.09, 0.24, 0.025], facecolor=ax_color)
ax_years = plt.axes([0.09, 0.05, 0.24, 0.025], facecolor=ax_color)

s_sigma = Slider(ax_sigma, "Reg. Stoch. (σ)", 0.0, 0.35, valinit=0.10, valstep=0.01)
s_alpha = Slider(ax_alpha, "Dispersal (α)", 1.0, 6.0, valinit=2.5, valstep=0.1)
s_x     = Slider(ax_x, "Area Scaling (x)", 0.6, 2.2, valinit=1.28, valstep=0.02)
s_years = Slider(ax_years, "Sim. Years", 100, 1000, valinit=500, valstep=50)

ax_radio = plt.axes([0.41, 0.03, 0.28, 0.18], facecolor=ax_color)
ax_radio.set_title("Virtual Experiments (Click to Switch)", fontsize=9.5, fontweight="bold")
radio_scenarios = RadioButtons(
    ax_radio,
    [
        "1. Whole Network (Fig. 2)",
        "2. Isolated Sub-Networks (Fig. 3)",
        "3. Remove Patch 1 Mainland (Fig. 6)",
        "4. Remove Middle Stepping-Stones (Fig. 7B)",
        "5. Remove Top 4 Hubs (Fig. 8)"
    ],
    active=0
)

ax_check = plt.axes([0.72, 0.11, 0.23, 0.09], facecolor=ax_color)
check_rescue = CheckButtons(ax_check, ["Include Rescue Effect (Eq. 3b)"], [True])

ax_btn = plt.axes([0.72, 0.04, 0.23, 0.055])
btn_rerun = Button(ax_btn, "Re-Run Stochastic Simulation", color="#dbeafe", hovercolor="#bfdbfe")

# Pin widget references onto the figure object so they are never garbage-collected
fig._widgets_ref = [s_sigma, s_alpha, s_x, s_years, radio_scenarios, check_rescue, btn_rerun]

def update_plots(val=None):
    sigma = float(s_sigma.val)
    alpha = float(s_alpha.val)
    x_param = float(s_x.val)
    years = int(s_years.val)
    scenario = radio_scenarios.value_selected
    rescue = bool(check_rescue.get_status()[0])

    p_n, p_m, p_s, occ_freq, active_mask = run_ifm_simulation(
        sigma=sigma, alpha=alpha, x_param=x_param, years=years,
        rescue_effect=rescue, scenario=scenario, n_replicates=6
    )

    # 1. Map
    ax_map.clear()
    sizes = (AREAS ** 0.74) * 420 + 20
    active_idx = np.where(active_mask)[0]
    ax_map.scatter(
        COORDS_M[active_idx, 0], COORDS_M[active_idx, 1],
        s=sizes[active_idx], c=occ_freq[active_idx],
        cmap="YlGnBu", vmin=0.0, vmax=1.0, edgecolors="black", linewidths=0.8, zorder=3
    )

    removed_idx = np.where(~active_mask)[0]
    if len(removed_idx) > 0:
        ax_map.scatter(
            COORDS_M[removed_idx, 0], COORDS_M[removed_idx, 1],
            s=sizes[removed_idx], facecolors="none", edgecolors="#dc2626",
            linewidths=1.8, linestyle="--", zorder=2
        )
        ax_map.scatter(
            COORDS_M[removed_idx, 0], COORDS_M[removed_idx, 1],
            s=45, c="#dc2626", marker="x", linewidths=1.8, zorder=4
        )

    rect = mpatches.Rectangle((630, 1730), 1120, 790, fill=False, edgecolor="#475569", linewidth=1.2)
    ax_map.add_patch(rect)
    ax_map.text(1780, 2100, "Middle\n(Stepping-Stone)", fontsize=8, color="#334155")
    ax_map.text(1100, 3950, "Northern Network (36)", fontsize=9, fontweight="bold", color="#1e3a8a")
    ax_map.text(950, 950, "Southern Network (24)", fontsize=9, fontweight="bold", color="#7c2d12")

    for hub_num, idx in HUB_INDICES.items():
        ax_map.text(
            COORDS_M[idx, 0], COORDS_M[idx, 1], str(hub_num),
            color="white" if occ_freq[idx] > 0.45 else "black",
            fontsize=8.5, fontweight="bold", ha="center", va="center", zorder=5
        )

    ax_map.set_xlim(0, 3000)
    ax_map.set_ylim(0, 4500)
    ax_map.set_xlabel("Distance (m)")
    ax_map.set_ylabel("Distance (m)")
    ax_map.set_title("Bodie Patch Network (Color = Incidence $J_i$)", fontsize=10.5, fontweight="bold")
    ax_map.grid(True, linestyle=":", alpha=0.4)

    # 2. Time Series
    t_axis = np.arange(years)
    for ax_ts, data, title, col in [
        (ax_north, p_n, "North (36 patches)", "#1d4ed8"),
        (ax_middle, p_m, "Middle (16 patches)", "#047857"),
        (ax_south, p_s, "South (24 patches)", "#b45309")
    ]:
        ax_ts.clear()
        for rep in range(data.shape[0]):
            ax_ts.plot(t_axis, data[rep], color=col, alpha=0.35, linewidth=0.9)
        ax_ts.plot(t_axis, np.mean(data, axis=0), color="black", linewidth=1.5)
        ax_ts.set_ylim(-0.03, 1.0)
        ax_ts.set_xlim(0, years)
        ax_ts.set_ylabel("Occupancy (p)", fontsize=8.5)
        ax_ts.set_title(title, fontsize=9.5, fontweight="bold", loc="left")
        ax_ts.grid(True, linestyle=":", alpha=0.5)
    ax_south.set_xlabel("Time (Years)", fontsize=9)

    # 3. Histogram
    ax_hist.clear()
    s_flat = p_s.flatten()
    bins = np.linspace(0.0, 0.9, 10)
    weights = np.ones_like(s_flat) / len(s_flat)
    ax_hist.hist(
        s_flat, bins=bins, weights=weights,
        orientation="horizontal", color="#d97706", edgecolor="black", alpha=0.85, rwidth=0.75
    )
    extinct_frac = np.mean(s_flat == 0.0)
    ax_hist.set_xlim(0, 1.0)
    ax_hist.set_ylim(-0.02, 0.95)
    ax_hist.set_xlabel("Proportion of Time")
    ax_hist.set_ylabel("Southern Patch Occupancy (p)")
    ax_hist.set_title(
        f"South Occupancy Distribution (Fig. 7)\nTime at Extinction (p = 0): {extinct_frac*100:.1f}%",
        fontsize=10, fontweight="bold"
    )
    ax_hist.grid(True, linestyle=":", alpha=0.5)

    fig.suptitle(
        f"Incidence Function Model: {scenario}  |  σ = {sigma:.2f}, α = {alpha:.1f}, x = {x_param:.2f}, "
        f"Rescue = {'ON' if rescue else 'OFF'}",
        fontsize=12, fontweight="bold"
    )
    fig.canvas.draw()
    fig.canvas.flush_events()

s_sigma.on_changed(update_plots)
s_alpha.on_changed(update_plots)
s_x.on_changed(update_plots)
s_years.on_changed(update_plots)
radio_scenarios.on_clicked(update_plots)
check_rescue.on_clicked(update_plots)
btn_rerun.on_clicked(update_plots)

update_plots()
plt.show(block=True)
