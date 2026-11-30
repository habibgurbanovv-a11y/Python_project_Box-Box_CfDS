import matplotlib.pyplot as plt
def plot_tyre_degradation(tyre_results,output_path):
        """
        Plot average lap time against tyre age for each compound.
        tyre_results: DataFrame containing compound, life, mean and count.
        output_path: Location where the chart will be saved.
        """

        plt.figure(figsize = (12,6))

        for compound in tyre_results["compound"].unique():
            compound_data = tyre_results[
                  tyre_results["compound"] == compound
            ]

            plt.plot(
                  compound_data["life"],
                  compound_data["mean"],
                  marker = "o",
                  label = compound
            )
        plt.xlabel("Tyre Age(Laps)")
        plt.ylabel("Average Lap Time (Seconds)")
        plt.title("2026 Australian GP - Tyre Degradation Analysis")
        plt.legend(title = "TYre Compound")
        plt.grid(True,alpha = 0.3)

        plt.tight_layout()
        plt.savefig(output_path,dpi = 300)
        plt.close()

def plot_tyre_strategy(tyre_strategy, output_path):
    """
    Plot tyre strategy as a timeline for each driver
    
    """

    plt.figure(figsize=(14,9))
    compound_colors = {
        "HARD": "lightgray",
        "MEDIUM": "gold",
        "SOFT": "red"
        }
    drivers = tyre_strategy["drv"].unique()
    used_compounds = set()


    for driver_index, driver in enumerate(drivers):

         driver_data = tyre_strategy[
              tyre_strategy["drv"] == driver
         ]

         for _, stint in driver_data.iterrows():
              compound = stint["compound"]
              first_lap = stint["first_lap"]
              last_lap = stint["last_lap"]

              plt.barh(

                   driver_index,
                   last_lap - first_lap + 1,
                   left = first_lap,
                   color = compound_colors.get(compound, "gray"),
                   edgecolor = "black",
                   label = (
                        compound
                        if compound not in used_compounds
                        else "_nolegend_"
                   )

              )
              used_compounds.add(compound)
    plt.yticks(range(len(drivers)),drivers)
    plt.gca().invert_yaxis()
    plt.xlabel("Race Lap")
    plt.ylabel("Driver")
    plt.title("2026 Australian GP - Tyre Strategy")
    plt.legend(title = "Tyre Compound")
    plt.grid(axis = "x", alpha = 0.3)
    plt.tight_layout()
    plt.savefig(output_path, dpi = 300)
    plt.close()
    