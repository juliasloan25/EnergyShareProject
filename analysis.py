# This file defines functions related to analyzing and
# communicating the results of the optimization, such as
# sensitivity analysis and plotting.

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

def emissions_by_tech(df, emission_factors) -> dict:
    """Annual CO2 emissions per technology, in gCO2.

    Returns a dict keyed by technology name ("nuclear", "hydro", "wind",
    "solar", "gas"). Used by both co2_per_kwh and plot_co2_pie.
    """

    technologies = ["nuclear", "hydro", "wind", "solar", "gas"]

    # Check that all required columns exist
    for technology in technologies:
        if technology not in df.columns:
            raise ValueError(f"Missing column: {technology}")

        if technology not in emission_factors:
            raise ValueError(f"Missing emission factor: {technology}")

    # kWh generated * gCO2/kWh = gCO2
    return {
        technology: float(df[technology].sum() * emission_factors[technology])
        for technology in technologies
    }


def co2_per_kwh(df, emission_factors) -> float:
    """Calculate annual CO2 emissions per kWh generated."""

    # Save per-technology emissions for reuse by plot_co2_pie
    emissions = emissions_by_tech(df, emission_factors)

    # Calculate total CO2 emissions and total annual electricity generation
    total_emissions = sum(emissions.values())
    total_generation = df[list(emissions.keys())].sum().sum()

    # Avoid division by zero
    if total_generation == 0:
        raise ValueError("Total electricity generation cannot be zero.")

    # Calculate average CO2 emissions per kWh
    co2_intensity = total_emissions / total_generation

    return float(co2_intensity)


def cc_stats(df) -> dict:
    """Calculate installed gas capacity and its load factor."""

    # Check that the gas column exists
    if "gas" not in df.columns:
        raise ValueError("Missing column: gas")

    # Calculate maximum gas generation (installed capacity) in MW
    installed_capacity = df["gas"].max() / 1000

    # Calculate average gas generation in kW
    average_generation = df["gas"].mean()

    # Calculate load factor
    if installed_capacity > 0:
        load_factor = average_generation / (installed_capacity * 1000)
    else:
        load_factor = 0.0

    # Return results as a dictionary
    return {
        "installed_gas_capacity_MW": float(installed_capacity),
        "gas_load_factor": float(load_factor)
    }


def spared_pct(df) -> float:
    """Calculate surplus electricity as a percentage of total production."""

    # Check that the required columns exist
    required_columns = ["curtailment", "total_generation"]

    for column in required_columns:
        if column not in df.columns:
            raise ValueError(f"Missing column: {column}")

    # Calculate total curtailed energy
    total_surplus = df["curtailment"].sum()

    # Calculate total electricity generated
    total_generation = df["total_generation"].sum()

    # Avoid division by zero
    if total_generation == 0:
        raise ValueError("Total generation cannot be zero.")

    # Calculate surplus percentage
    surplus_percentage = (total_surplus / total_generation) * 100

    return float(surplus_percentage)

def _draw_week(ax, df, demand, start_hour, title):
    """Draw one week of dispatch onto `ax`. Returns the twin axis."""

    # =====================================================
    # 1. CHECK DATA
    # =====================================================

    required_columns = [
        "nuclear",
        "hydro",
        "wind",
        "solar",
        "gas",
        "battery_charge",
        "battery_discharge",
        "soc"
    ]

    for column in required_columns:
        if column not in df.columns:
            raise ValueError(f"Missing column: {column}")

    # Select 168 hours (one week)
    end_hour = start_hour + 168

    if end_hour > len(df):
        raise ValueError("Not enough data for a complete 168-hour week.")

    week = df.iloc[start_hour:end_hour]

    # Demand can be passed as a separate array or Series
    demand_week = np.asarray(demand)[start_hour:end_hour]

    if len(demand_week) != 168:
        raise ValueError("Demand must contain 168 values for the selected week.")

    # =====================================================
    # 2. POWER DATA (kW)
    # =====================================================

    nuclear = week["nuclear"].to_numpy()
    hydro = week["hydro"].to_numpy()
    wind = week["wind"].to_numpy()
    solar = week["solar"].to_numpy()
    gas = week["gas"].to_numpy()

    battery_discharge = week["battery_discharge"].to_numpy()
    battery_charge = week["battery_charge"].to_numpy()

    # Represent charging as negative power
    battery_charge_negative = -battery_charge

    # Storage energy (kWh)
    C_storage = df.attrs.get("C_storage")

    if C_storage is None:
        raise ValueError("C_storage is missing from df.attrs.")

    storage = week["soc"].to_numpy() * C_storage

    hours = np.arange(168)

    # =====================================================
    # 3. GENERATION STACKPLOT
    # =====================================================

    ax.stackplot(
        hours,
        nuclear,
        hydro,
        wind,
        solar,
        gas,
        battery_discharge,
        labels=[
            "Nuclear",
            "Hydro",
            "Wind",
            "Solar",
            "Gas",
            "Battery discharge"
        ],
        alpha=0.8
    )

    # Battery charging below zero
    ax.fill_between(
        hours,
        0,
        battery_charge_negative,
        label="Battery charge",
        alpha=0.6
    )

    # =====================================================
    # 4. DEMAND LINE (RED)
    # =====================================================

    ax.plot(
        hours,
        demand_week,
        color="red",
        linewidth=2,
        label="Demand",
        zorder=5
    )

    # =====================================================
    # 5. STORAGE LINE (BLACK) - RIGHT AXIS
    # =====================================================

    ax2 = ax.twinx()

    ax2.plot(
        hours,
        storage,
        color="black",
        linewidth=2,
        linestyle="-",
        label="Storage",
        zorder=6
    )

    # =====================================================
    # 6. LABELS AND TITLE
    # =====================================================

    ax.set_title(title)
    ax.set_xlabel("Hour")
    ax.set_ylabel("Power (kW)")
    ax2.set_ylabel("Stored energy (kWh)")
    # Make the right axis use scientific notation to save space.
    ax2.ticklabel_format(style="sci", axis="y", scilimits=(5, 5))
    ax.set_xlim(0, 167)
    ax.set_xticks(np.arange(0, 168, 24))
    ax.grid(axis="y", alpha=0.3)

    return ax2


def plot_week(df, demand, start_hour=0):
    """One-week dispatch stackplot. Returns the figure."""

    fig, ax = plt.subplots(figsize=(15, 6))
    ax2 = _draw_week(ax, df, demand, start_hour, "Electricity Dispatch Over One Week")

    # Combined legend outside the axis (power handles + storage line)
    handles1, labels1 = ax.get_legend_handles_labels()
    handles2, labels2 = ax2.get_legend_handles_labels()
    ax.legend(
        handles1 + handles2,
        labels1 + labels2,
        loc="center left",
        bbox_to_anchor=(1.08, 0.5),
        frameon=False,
        fontsize=9,
    )

    fig.tight_layout()
    return fig


# Representative weeks for each southern-hemisphere season.
# The data in run.py has already been rolled by 182 days so that hour 0
# corresponds roughly to the start of January.
SEASON_WEEKS = [
    ("Summer (Jan)",   0 * 24),
    ("Autumn (Apr)",  90 * 24),
    ("Winter (Jul)", 181 * 24),
    ("Spring (Oct)", 273 * 24),
]


def plot_seasonal_weeks(df, demand, save_path=None):
    """2x2 figure: one one-week dispatch stackplot per season."""

    fig, axes = plt.subplots(2, 2, figsize=(18, 10))

    # Only draw axis labels on the outer borders of the 2x2 grid:
    #   - "Power (kW)"        on the left column
    #   - "Stored energy..."  on the right column
    #   - "Hour"              on the bottom row
    outer_left   = {axes[0, 0], axes[1, 0]}
    outer_right  = {axes[0, 1], axes[1, 1]}
    outer_bottom = {axes[1, 0], axes[1, 1]}

    last_ax = None
    last_ax2 = None
    for ax, (title, start) in zip(axes.flat, SEASON_WEEKS):
        ax2 = _draw_week(ax, df, demand, start, title)
        if ax not in outer_left:
            ax.set_ylabel("")
        if ax not in outer_right:
            ax2.set_ylabel("")
        if ax not in outer_bottom:
            ax.set_xlabel("")
        last_ax = ax
        last_ax2 = ax2

    # Single shared legend at the bottom, pulled from the last panel
    handles1, labels1 = last_ax.get_legend_handles_labels()
    handles2, labels2 = last_ax2.get_legend_handles_labels()
    fig.legend(
        handles1 + handles2,
        labels1 + labels2,
        loc="lower center",
        bbox_to_anchor=(0.5, -0.02),
        ncol=4,
        frameon=False,
        fontsize=10,
    )

    fig.suptitle("Electricity dispatch during one week of each season")
    # Extra w_pad/h_pad puts space between subplots so the tick
    # numbers on adjacent panels don't collide.
    fig.tight_layout(rect=(0, 0.04, 1, 0.97), w_pad=4, h_pad=3)

    if save_path is not None:
        fig.savefig(save_path, bbox_inches="tight")

    return fig


def plot_pie(df, save_path=None):
    """Plot the annual contribution of each technology and storage.

    If save_path is given, save the figure to that path (in addition to
    showing it interactively).
    """

    # Define the columns and labels for the pie chart
    columns = [
        "nuclear",
        "hydro",
        "wind",
        "solar",
        "gas",
        "battery_discharge"
    ]

    labels = [
        "Nuclear",
        "Hydro",
        "Wind",
        "Solar",
        "Gas",
        "Storage"
    ]

    # Check that all required columns exist
    for column in columns:
        if column not in df.columns:
            raise ValueError(f"Missing column: {column}")

    # Calculate annual energy supplied by each source
    annual_energy = df[columns].sum()

    # Calculate total electricity supplied
    total_energy = annual_energy.sum()

    if total_energy == 0:
        raise ValueError("Total energy supplied cannot be zero.")

    # Build legend labels with percentages inline; keep the pie itself clean.
    percentages = 100 * annual_energy / total_energy
    legend_labels = [
        f"{label} ({pct:.1f}%)" for label, pct in zip(labels, percentages)
    ]

    # Create pie chart
    plt.figure(figsize=(9, 7))
    wedges, _ = plt.pie(
        annual_energy,
        startangle=90,
        radius=0.85,
    )

    # Legend to the right of the pie, outside the plot area.
    plt.legend(
        wedges, legend_labels,
        loc="center left", bbox_to_anchor=(1.0, 0.5), frameon=False,
    )

    plt.title("Annual Electricity Supply Mix", pad=20)
    plt.axis("equal")
    plt.tight_layout()

    # Save before show(): with some backends the figure is closed when
    # the user dismisses the window.
    if save_path is not None:
        plt.savefig(save_path, bbox_inches="tight")

    plt.show()


def plot_investment_pie(fractions, save_path=None):
    """Pie of investment share by technology (nuclear / wind / solar / storage).

    `fractions` is the dict returned as result["fractions"] from optimize_mix.
    Styled to match plot_pie so the two pies can sit side-by-side.
    """

    # Only the four decision variables of the optimizer appear here: hydro,
    # gas, and battery_discharge are not independent investments in the model.
    labels_map = {
        "nuclear": "Nuclear",
        "wind":    "Wind",
        "solar":   "Solar",
        "storage": "Storage",
    }

    # Colors chosen to match plot_pie, where slices get matplotlib's default
    # C0..C5 in the order nuclear/hydro/wind/solar/gas/battery_discharge.
    # Storage here = battery_discharge there, so storage -> C5 (brown).
    color_map = {
        "nuclear": "C0",  # blue
        "wind":    "C2",  # green
        "solar":   "C3",  # red
        "storage": "C5",  # brown
    }

    techs  = list(labels_map.keys())
    labels = [labels_map[t] for t in techs]
    values = [fractions[t] for t in techs]
    colors = [color_map[t] for t in techs]

    total = sum(values)
    if total == 0:
        raise ValueError("Investment fractions sum to zero.")

    percentages = [100 * v / total for v in values]
    legend_labels = [
        f"{lab} ({pct:.1f}%)" for lab, pct in zip(labels, percentages)
    ]

    # Create pie chart
    plt.figure(figsize=(9, 7))
    wedges, _ = plt.pie(
        values,
        startangle=90,
        radius=0.85,
        colors=colors,
    )

    # Legend to the right of the pie, outside the plot area.
    plt.legend(
        wedges, legend_labels,
        loc="center left", bbox_to_anchor=(1.0, 0.5), frameon=False,
    )

    plt.title("Investment Share", pad=20)
    plt.axis("equal")
    plt.tight_layout()

    if save_path is not None:
        plt.savefig(save_path, bbox_inches="tight")

    plt.show()


def plot_co2_pie(df, emission_factors, save_path=None):
    """Plot the annual CO2 emissions by technology as a pie chart.

    If save_path is given, save the figure to that path (in addition to
    showing it interactively).
    """

    # Reuse the per-technology emissions computation from emissions_by_tech
    emissions = emissions_by_tech(df, emission_factors)

    total_emissions = sum(emissions.values())

    if total_emissions == 0:
        raise ValueError("Total emissions cannot be zero.")

    labels = [technology.capitalize() for technology in emissions.keys()]

    # Build legend labels with percentages inline; keep the pie itself clean.
    values = list(emissions.values())
    legend_labels = [
        f"{label} ({100 * v / total_emissions:.1f}%)"
        for label, v in zip(labels, values)
    ]

    # Create pie chart
    plt.figure(figsize=(9, 7))
    wedges, _ = plt.pie(
        values,
        startangle=90,
        radius=0.85,
    )

    # Legend to the right of the pie, outside the plot area.
    plt.legend(
        wedges, legend_labels,
        loc="center left", bbox_to_anchor=(1.0, 0.5), frameon=False,
    )

    # 1 Mt CO2 = 1e12 gCO2. Report in Mt because annual emissions at this
    # scale are typically 0.5-few Mt.
    plt.title(
        "Annual CO2 Emissions by Technology\n"
        f"Total: {total_emissions / 1e12:.2f} Mt CO2/year",
        pad=20,
    )
    plt.axis("equal")
    plt.tight_layout()

    # Save before show(): with some backends the figure is closed when
    # the user dismisses the window.
    if save_path is not None:
        plt.savefig(save_path, bbox_inches="tight")

    plt.show()


def sensitivity_analysis(profiles, demand, pop, costs, scenarios) -> pd.DataFrame:
    """Evaluate how changes in assumptions affect gas use
    and other key results."""


if __name__ == "__main__":
    # Integration smoke test: run each analysis function on a real,
    # full-year scenario. Uses a fixed (non-optimized) budget split so
    # the test is fast — the optimizer is tested in optimization.py.
    import matplotlib
    matplotlib.use("Agg", force=True)  # make plt.show() a no-op for the test

    from resources import load_resource_data, build_profiles, demand_profile
    from optimization import capacities_from_investment, simulate_year
    from constants import CITY, COSTS, EMISSION_FACTORS

    print("=" * 60)
    print("analysis.py smoke test")
    print("=" * 60)

    # [1] Build a real scenario.
    print("\n[1] Setting up scenario")
    data = load_resource_data(
        "POWER_Point_Hourly_20250101_20251231_038d03S_057d55W_UTC.csv",
        "river_flow_norm.csv",
        "demand_data2026.dat",
    )
    profiles = build_profiles(data)
    demand = demand_profile(data["demand_per_capita"], CITY["pop"])

    fractions = {"nuclear": 0.4, "wind": 0.3, "solar": 0.2, "storage": 0.1}
    caps = capacities_from_investment(fractions, COSTS)
    df = simulate_year(caps, profiles, demand)

    print(f"  fractions: {fractions}")
    print(f"  gas: {df['gas'].sum() / 1e9:.2f} TWh/year")

    # [2] co2_per_kwh
    print("\n[2] co2_per_kwh")
    co2 = co2_per_kwh(df, EMISSION_FACTORS)
    print(f"  CO2 intensity: {co2:.1f} gCO2/kWh")

    # [3] cc_stats
    print("\n[3] cc_stats")
    stats = cc_stats(df)
    print(f"  installed gas capacity: {stats['installed_gas_capacity_MW']:.1f} MW")
    print(f"  gas load factor:        {stats['gas_load_factor'] * 100:.1f} %")

    # [4] spared_pct
    print("\n[4] spared_pct")
    spared = spared_pct(df)
    print(f"  spared (curtailed): {spared:.1f} % of total production")

    # [5] plot_pie and plot_co2_pie: just check they run end-to-end without
    #     raising. With the Agg backend, plt.show() warns but is a no-op;
    #     suppress it.
    print("\n[5] plot_pie / plot_co2_pie")
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        plot_pie(df)
        plot_co2_pie(df, EMISSION_FACTORS)
    plt.close("all")
    print("  ran without error")
