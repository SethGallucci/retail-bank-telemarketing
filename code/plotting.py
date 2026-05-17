import types
from math import ceil
from typing import Any
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import shap
from matplotlib.figure import Figure
from sklearn.inspection import PartialDependenceDisplay
import matplotlib.patheffects as path_effects

colors: dict[str, str] = dict(
    primary="#00CCCC",       # Topaz
    secondary="#CC0066",     # Deep Pink
    accent="#f0ad4e",        # Butterscotch
    background="#ffffff",    # White
    text="#2c3e50",          # Dark Blue-Grey
    grid="#e0e0e0",          # Silver
)

variable_name_map = {
    "age": "Customer Age",
    "age_is_missing": "Age is Missing",
    "contact_medium": "Contact Method",
    "contacted_in_prev_campaign": "Contacted in Previous Campaign",
    "days_since_prev_campaign_contact": "Days Since Contacted Last Campaign",
    "days_since_prev_campaign_contact_is_missing": "Days Since Contacted Last Campaign is Missing",
    "education": "Education",
    "employment_rate_1k": "Employment Rate (per 1,000)",
    "employment_rate_1k_is_missing": "Employment Rate (per 1,000) is Missing",
    "euribor_3_month_rate": "3-Month Euribor",
    "euribor_3_month_rate_is_missing": "3-Month Euribor is Missing",
    "has_credit_in_default": "Has Credit in Default",
    "has_housing_loan": "Housing Loan",
    "has_personal_loan": "Has Personal Loan",
    "job_type": "Customer Job Title",
    "marital_status": "Marital Status",
    "n_contacts_this_campaign": "Times Contacted (This Campaign)",
    "n_contacts_this_campaign_is_missing": "Times Contacted (This Campaign) is Missing",
    "prev_campaign_outcome": "Previous Campaign Success",
    "prev_contact_day_of_week": "Previous Contact Day of Week",
    "prev_contact_month": "Previous Contact Month",
}


def apply_plotting_theme():
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial"],
        "axes.facecolor": colors["background"],
        "axes.edgecolor": colors["text"],
        "axes.labelcolor": colors["text"],
        "axes.spines.top": False,
        "axes.spines.right": False,
        "xtick.color": colors["text"],
        "ytick.color": colors["text"],
        "grid.color": colors["grid"],
        "grid.linestyle": "--",
        "grid.linewidth": 0.5,
        "legend.frameon": False,
        "axes.titleweight": "bold",
        "axes.titlesize": 14,
        "axes.labelsize": 12,
        "figure.figsize": (10, 6),
    })
    sns.set_style("white")


def save_figure(
    fig,
    name: str,
    output_dir: str | Path = "../plots/",
    dpi: int = 300,
    bbox_inches: str = "tight",
    format: str = "png",
    show: bool = True,
    close: bool = True,
):

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    filepath = output_dir / f"{name}.{format}"

    fig.savefig(
        filepath,
        dpi=dpi,
        bbox_inches=bbox_inches,
        format=format
    )

    if show:
        try:
            from IPython.display import display
            display(fig)
        except Exception:
            pass

    if close:
        plt.close(fig)


def plot_target_distribution(
    series: pd.Series,
    title: str="Target Distribution"
) -> tuple[Figure, Any]:

    plot_df = (
        series.value_counts()
        .to_frame(name="count")
        .assign(proportion=lambda x: x["count"] / x["count"].sum())
        .reset_index()
        .rename(columns={series.name: "status"})
        .sort_values("status", ascending=False)
    )

    fig, ax = plt.subplots()

    color_map = {
        False: colors["secondary"],
        True: colors["primary"],
    }
    for _, row in plot_df.iterrows():
        val = row["status"]
        cnt = row["count"]
        prop = row["proportion"]

        bar_color = color_map.get(val, "gray")

        bar = ax.bar(
            str(val),
            cnt,
            color=bar_color,
            linewidth=0.5,
            alpha=0.85
        )

        label = f"{int(cnt)}\n({prop:.1%})"
        ax.text(
            str(val),
            cnt + (cnt * 0.02),
            label,
            ha="center",
            va="bottom",
            fontsize=10,
            fontweight="bold"
        )

    ax.set_title(title, pad=20, fontsize=14, fontweight='bold')
    ax.set_ylabel("Count", fontsize=12)
    ax.set_xlabel("Subscribed Status", fontsize=12)

    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.grid(axis='y', linestyle='--', alpha=0.3)

    plt.tight_layout()
    return fig, ax


def plot_precision_recall_curve(
    df: pd.DataFrame,
    auc_score: float,
    model_name: str,
) -> tuple[Figure, Any]:

    fig, ax = plt.subplots()

    ax.plot(
        df["Recall"],
        df["Precision"],
        color=colors["primary"],
        linewidth=2.5,
        label="PR Curve"
    )

    ax.set_title(f"{model_name} - Precision-Recall Curve\n(AUC: {auc_score:.4f})", pad=20)
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")

    ax.set_xlim((0.0, 1.05))
    ax.set_ylim((0.0, 1.05))

    ax.grid(True, axis="both")

    plt.tight_layout()
    return fig, ax


def plot_stacked_proportion_bar(
    dataframe: pd.DataFrame,
    variable: str,
) -> tuple[Figure, Any]:

    plot_df = (
        dataframe
        .groupby([variable, "subscribed"])
        .size()
        .reset_index(name="count")
    )

    plot_df["proportion"] = (
        plot_df["count"] / plot_df.groupby(variable)["count"].transform("sum")
    )

    pivot_df = plot_df.pivot(
        index=variable,
        columns="subscribed",
        values="proportion"
    )

    fig, ax = plt.subplots()

    color_map = {
        False: colors["secondary"],
        True: colors["primary"],
    }

    bottom = None

    for status in [True, False]:
        values = pivot_df[status] if status in pivot_df.columns else 0

        bars = ax.bar(
            pivot_df.index.astype(str),
            values,
            bottom=bottom,
            color=color_map.get(status, "gray"),
            alpha=0.85,
            linewidth=0.0,
            label=str(status),
        )

        for bar in bars:
            height = bar.get_height()
            if height > 0:
                ax.text(
                    bar.get_x() + bar.get_width() / 2,
                    bar.get_y() + height / 2,
                    f"{height:.1%}",
                    ha="center",
                    va="center",
                    fontsize=8,
                    fontweight="bold",
                    color="white",
                )

        bottom = values if bottom is None else bottom + values

    var_name_formatted = variable_name_map.get(variable, variable)
    ax.set_title(
        f"Subscription Outcomes by {var_name_formatted}",
        pad=20,
        fontsize=14,
        fontweight="bold",
    )
    ax.set_ylabel("Proportion", fontsize=12)
    ax.set_xlabel(var_name_formatted, fontsize=12)

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", linestyle="--", alpha=0.3)
    ax.tick_params(axis="x", labelrotation=45)
    plt.setp(ax.get_xticklabels(), ha="right")

    ax.legend(
        title="Subscribed",
        loc="center left",
        bbox_to_anchor=(1.02, 0.5),
        frameon=False
    )

    plt.tight_layout(rect=[0, 0, 0.85, 1])
    return fig, ax


def plot_histogram(
    dataframe: pd.DataFrame,
    variable: str,
    show_kde: bool = True
) -> tuple[Figure, Any]:

    fig, ax = plt.subplots()

    sns.histplot(
        data=dataframe,
        x=variable,
        color=colors["primary"],
        element="step",
        linewidth=2,
        stat="density",
        ax=ax
    )

    if show_kde:
        sns.kdeplot(
            data=dataframe,
            x=variable,
            color=colors["secondary"],
            linewidth=3,
            ax=ax
        )

    var_name_formatted = variable_name_map.get(variable, variable)

    ax.set_title(f"Distribution of {var_name_formatted}", pad=20, fontsize=14, fontweight='bold')
    ax.set_xlabel(var_name_formatted, fontsize=12)
    ax.set_ylabel("Density", fontsize=12)

    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

    ax.grid(axis='y', linestyle='--', alpha=0.3)

    plt.tight_layout()
    return fig, ax


def plot_confusion_matrix_table(
    predicted,
    actual,
    title: str
) -> tuple[Figure, Any]:
    """
    Plot a pandas confusion matrix as a simple matplotlib table.
    """

    cm = pd.crosstab(
        predicted,
        actual,
        rownames=["Actual"],
        colnames=["Predicted"],
    )

    fig, ax = plt.subplots(figsize=(4, 4 * 0.6))
    ax.axis("off")

    table = ax.table(
        cellText=cm.values,
        rowLabels=cm.index,
        colLabels=cm.columns,
        cellLoc="center",
        loc="center"
    )

    # Compact styling
    table.auto_set_font_size(False)
    table.set_fontsize(11)
    table.scale(1.0, 1.2)

    # Header styling
    for (row, col), cell in table.get_celld().items():
        if row == 0 or col == -1:
            cell.set_text_props(weight="bold")
            cell.set_facecolor(colors["primary"])

    ax.set_title(
        title,
        x=0.42,  # tweak this (0 = far left, 0.5 = center)
        pad=-40,
        fontsize=12,
        fontweight="bold"
    )

    plt.tight_layout()
    return fig, ax


def plot_feature_importance(df: pd.DataFrame, title: str) -> tuple[Figure, Any]:

    plot_df = (
        df
        .sort_values(by="Importance_Percent", ascending=True)
        .assign(Feature=lambda d:
            d
            ["Feature"]
            .map(variable_name_map)
            .fillna(d["Feature"])
        )
    )

    fig, ax = plt.subplots()

    ax.barh(
        plot_df["Feature"],
        plot_df["Importance_Percent"],
        color=colors["primary"],
        alpha=0.85
    )

    ax.set_title(title, pad=20)
    ax.set_xlabel("Importance (%)")
    ax.set_ylabel("")

    i: int
    v: float
    for i, v in enumerate(plot_df["Importance_Percent"]):
        ax.text(
            v + 0.5,
            i,
            f"{v:.1f}%",
            va="center",
            fontsize=10,
            color=colors["text"]
        )

    ax.set_xlim(0, max(plot_df["Importance_Percent"]) * 1.2)
    ax.grid(True, axis="x", linestyle="--", alpha=0.5)

    plt.tight_layout()
    return fig, ax


def plot_shap_summary(model, test_data: pd.DataFrame, max_display: int=10) -> Figure:

    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(test_data)

    shap.summary_plot(
        shap_values,
        test_data.rename(columns=variable_name_map),
        max_display=max_display,
        show=False
    )

    ax = plt.gca()

    plt.title("Feature Impact on Subscription Probability", pad=20)
    plt.xlabel("Less Likely" + " "*19 + "More Likely\nImpact on Subscription")

    ax.xaxis.set_label_coords(0.51, -0.08)
    ax.xaxis.label.set_fontsize(11)

    plt.tight_layout()
    return plt.gcf()


def plot_pdp_dashboard(
    estimator,
    df: pd.DataFrame,
    features: list[str],
    plots_per_row=2
) -> Figure:

    # Monkey patch estimator for compatibility.
    if not callable(getattr(estimator, "decision_function", None)):
        estimator.decision_function = types.MethodType(
            lambda self, x: self.predict(x, raw_score=True),
            estimator
        )

    num_features = len(features)
    num_rows = ceil(num_features / plots_per_row)

    fig, axes = plt.subplots(
        num_rows,
        plots_per_row,
        figsize=(plots_per_row * 5, num_rows * 4)
    )

    if num_features == 1:
        axes_flat = [axes]
    else:
        axes_flat = axes.flatten()

    i = 0
    for i, feature in enumerate(features):
        ax = axes_flat[i]

        is_categorical = (
            df[feature].dtype.name in ["category", "bool"] or
            df[feature].nunique() <= 10
        )

        display_name = variable_name_map.get(feature, feature)

        pdp = PartialDependenceDisplay.from_estimator(
            estimator=estimator,
            X=df,
            features=[feature],
            categorical_features=[feature] if is_categorical else None,
            ax=ax,
            kind="average",
            response_method="decision_function",
            line_kw={"linewidth": 2, "color": colors["primary"]},
        )

        # Whoever made the from_estimator method deserves the Black Hole of
        # Calcutta.
        if is_categorical:
            pdp.plot(
                ax=pdp.axes_,
                bar_kw={
                    "color": colors["primary"],
                    "alpha": 0.9,
                },
            )

        ax.set_title(display_name, fontsize=14, fontweight="bold", pad=10)
        ax.set_xlabel("")
        ax.xaxis.get_label().set_visible(False)
        ax.set_ylabel("Partial dependence", fontsize=10)
        ax.grid(True, linestyle="--", alpha=0.5)

    for j in range(i + 1, len(axes_flat)):
        fig.delaxes(axes_flat[j])

    for ax in fig.get_axes():
        ax.set_xlabel("")
        ax.xaxis.label.set_visible(False)

    plt.tight_layout()
    return fig


def plot_decile_lift(y_true, y_probs) -> tuple[Figure, Any]:

    df = pd.DataFrame({
        "actual": y_true,
        "probs": y_probs
    })

    baseline_rate = df["actual"].mean()

    lift_df = (
        df
        .sort_values(by="probs", ascending=False)
        .reset_index(drop=True)
        .assign(decile=lambda d: d.index // (len(d) // 10) + 1)
        .assign(decile=lambda d:
            d
            ['decile']
            .clip(upper=10)
        )
        .groupby("decile")
        ["actual"]
        .mean()
        .reset_index()
        .rename(columns={"actual": "conversion_rate"})
        .assign(lift=lambda d: d["conversion_rate"] / baseline_rate)
    )

    fig, ax = plt.subplots()

    bars = ax.bar(
        lift_df["decile"],
        lift_df["conversion_rate"] * 100,
        color=colors["primary"],
        alpha=0.8,
        label="Model Conversion Rate"
    )

    for bar, lift in zip(bars, lift_df["lift"]):
        height = bar.get_height()
        ax.text(
            bar.get_x() + bar.get_width()/2,
            height + 0.5,
            f"{lift:.1f}x",
            ha="center", va="bottom", fontsize=10, fontweight='bold'
        )

    ax.axhline(baseline_rate * 100, color=colors["secondary"],
               linestyle="--", linewidth=2, label=f"Baseline ({baseline_rate*100:.1f}%)")

    ax.set_title("Model Lift by Decile", pad=20)
    ax.set_xlabel("Decile (1 = Top 10% Most Likely)")
    ax.set_ylabel("Actual Conversion Rate (%)")
    ax.set_xticks(range(1, 11))
    ax.legend(loc="upper right")

    plt.tight_layout()
    return fig, ax


def plot_cumulative_lift(y_true, y_probs) -> Figure:

    df = pd.DataFrame({
        "actual": y_true,
        "proba": y_probs
    })

    baseline_rate = df["actual"].mean()

    df = (
        df
        .sort_values(
            by="proba",
            ascending=False
        )
        .reset_index(drop=True)
        .assign(cumulative_conversion_rate=lambda d: (
            d["actual"].cumsum() / np.arange(1, len(d) + 1))
        )
        .assign(cumulative_lift=lambda d: (
            d["cumulative_conversion_rate"] / baseline_rate)
        )
        .assign(k_percent=lambda d: (
            100 * np.arange(1, len(d) + 1) / len(d))
        )
    )

    fig, ax = plt.subplots()

    ax.axhline(1.0, color=colors["secondary"], linestyle="--", linewidth=2, label="Baseline (Random)")

    ax.plot(
        df["k_percent"],
        df["cumulative_lift"],
        color=colors["primary"],
        linewidth=3,
        label="Model Cumulative Lift"
    )

    ax.set_title("Cumulative Lift Chart", pad=20)
    ax.set_xlabel("Top k% of Customers Contacted")
    ax.set_ylabel("Cumulative Lift Multiplier")
    ax.set_xlim(0, 100)
    ax.set_ylim(0, df["cumulative_lift"].max() * 1.1)
    ax.legend(loc="upper right")
    ax.grid(True, linestyle='--', alpha=0.5)

    plt.tight_layout()
    return fig


# def plot_cumulative_gains(y_true, y_probs) -> tuple[Figure, Any]:
#
#     df = pd.DataFrame({
#         "actual": y_true,
#         "proba": y_probs
#     })
#
#     total_positives = df["actual"].sum()
#
#     df = df.sort_values(by="proba", ascending=False).reset_index(drop=True)
#
#     df["cumulative_positives"] = df["actual"].cumsum()
#
#     df["cumulative_gain"] = df["cumulative_positives"] / total_positives
#
#     df["population_percent"] = 100 * (np.arange(1, len(df) + 1) / len(df))
#
#     fig, ax = plt.subplots()
#
#     ax.plot(
#         df["population_percent"],
#         df["cumulative_gain"],
#         color=colors["primary"],
#         linewidth=3,
#         label="Model Cumulative Gain"
#     )
#
#     ax.plot(
#         [0, 100],
#         [0, 1],
#         color=colors["secondary"],
#         linestyle="--",
#         linewidth=2,
#         label="Random Baseline"
#     )
#
#     ax.set_title("Cumulative Gains Chart", pad=20)
#     ax.set_xlabel("Percentage of Customers Contacted")
#     ax.set_ylabel("Percentage of Positives Captured")
#     ax.set_xlim(0, 100)
#     ax.set_ylim(0, 1.05)
#     ax.grid(True, linestyle='--', alpha=0.5)
#     ax.legend(loc="lower right")
#
#     plt.tight_layout()
#     return fig, ax

def plot_cumulative_gains(y_true, y_probs) -> tuple[Figure, Any]:
    # 1. Process data using method chaining
    df = (
        pd.DataFrame({"actual": y_true, "proba": y_probs})
        .sort_values("proba", ascending=False)
        .reset_index(drop=True)
        .assign(
            cumulative_positives=lambda x: x["actual"].cumsum(),
            cumulative_gain=lambda x: x["cumulative_positives"] / x["actual"].sum(),
            population_percent=lambda x: 100 * (np.arange(1, len(x) + 1) / len(x))
        )
    )

    fig, ax = plt.subplots(figsize=(10, 6))

    # 2. Plot the main curve
    ax.plot(
        df["population_percent"],
        df["cumulative_gain"],
        color=colors["primary"],
        linewidth=3,
        label="Model Cumulative Gain",
        zorder=1
    )

    # 3. Identify and plot deciles (Stopping at 90% per your request)
    decile_indices = [int(p * len(df) / 100) - 1 for p in range(10, 100, 10)]
    decile_df = df.iloc[[i for i in decile_indices if i >= 0]]

    ax.scatter(
        decile_df["population_percent"],
        decile_df["cumulative_gain"],
        color=colors["primary"],
        edgecolor="white",
        linewidth=1.5,
        s=100,
        zorder=4
    )

    # 4. Add annotated labels (Left-aligned with White Halo)
    for _, row in decile_df.iterrows():
        ax.annotate(
            f"{row['cumulative_gain']:.2f}",
            xy=(row["population_percent"], row["cumulative_gain"]),
            xytext=(0, -8),
            textcoords="offset points",
            ha='center',
            va='top',
            fontsize=12,
            fontweight='bold',
            color=colors["primary"],
            zorder=5,
            path_effects=[path_effects.withStroke(linewidth=4, foreground='white')]
        )

    # 5. Plot the Baseline and Finalize Styling
    ax.plot([0, 100], [0, 1], color=colors["secondary"], linestyle="--", linewidth=2, label="Random Baseline", zorder=0)

    ax.set(
        title="Cumulative Gains Chart",
        xlabel="Percentage of Customers Contacted (%)",
        ylabel="Percentage of Positives Captured",
        xlim=(0, 105),
        ylim=(0, 1.05)
    )
    ax.grid(True, linestyle='--', alpha=0.4)
    ax.legend(loc="lower right")

    plt.tight_layout()
    return fig, ax