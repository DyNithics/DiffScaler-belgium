import geopandas as gpd
from matplotlib import pyplot as plt
import matplotlib.patches as patches
import xarray as xr
import pandas as pd
import numpy as np
import json
import torch
from pysteps.visualization.spectral import plot_spectrum1d
import seaborn as sns

def from_torchtensor_to_xarray(torch_tensor, target_grid, coords_name='lat_lon'):
    numpy_array = torch_tensor
    numpy_array = numpy_array.detach().cpu()
    numpy_array = numpy_array.numpy()
    target_lats = target_grid.coords['y'].values
    target_lons = target_grid.coords['x'].values
    if coords_name == 'lat_lon':
        ds = xr.DataArray(numpy_array, coords={'lat': target_lats, 'lon': target_lons}, dims=['lat','lon'])
    elif coords_name == 'y_x':
        ds = xr.DataArray(numpy_array, coords={'y': target_lats, 'x': target_lons}, dims=['y','x'])
    else:
        print('Un-recognized string for coords_name')
    return ds


def show_snapshots(
    spat_dist_df: pd.DataFrame,
    target_res: str,
    output_dir: str,
    grid_definition_file,
    main_title: str = None,
    borders_file: str = None,
):
    """
    Plot Belgium snapshots.

    Layout
    ------
    Rows:
        2 m temperature
        10 m wind speed

    Columns:
        ERA5, CERRA, Quadratic Interp., UNET, GAN, LDM_res
        (only models present in the DataFrame are plotted)

    Notes
    -----
    - Country polygons are drawn as outlines only.
    - Temperature uses one common colour scale across all models.
    - Wind speed uses one common colour scale across all models.
    - Wind vectors are overlaid for UV.
    """

    if spat_dist_df.empty:
        raise ValueError("spat_dist_df is empty.")

    # ============================================================
    # 1. Target grid
    # ============================================================
    target_grid = get_target_grid(
        target_res=target_res,
        grid_definition_file=grid_definition_file,
    )

    x_values = np.asarray(target_grid.coords["x"].values)
    y_values = np.asarray(target_grid.coords["y"].values)

    x_lim = [
        float(np.min(x_values)),
        float(np.max(x_values)),
    ]

    y_lim = [
        float(np.min(y_values)),
        float(np.max(y_values)),
    ]


    # ============================================================
    # 2. Borders
    # ============================================================
    gdf_bn = None

    if borders_file:
        gdf_bn = gpd.read_file(borders_file)

        if (
            gdf_bn.crs is not None
            and str(gdf_bn.crs).upper() != "EPSG:3035"
        ):
            gdf_bn = gdf_bn.to_crs("EPSG:3035")


    # ============================================================
    # 3. Model order
    # ============================================================
    model_order = [
        "ERA5",
        "CERRA",
        "AROME",
        "COSMO-CLM",
        "Quadratic Interp.",
        "UNET",
        "GAN",
        "LDM_res",
    ]

    available_models = set(
        spat_dist_df["model"].dropna().unique()
    )

    my_models = [
        model
        for model in model_order
        if model in available_models
    ]

    # Add any unexpected models at the end
    my_models.extend(
        model
        for model in spat_dist_df["model"].dropna().unique()
        if model not in my_models
    )

    if not my_models:
        raise ValueError(
            "No models were found in spat_dist_df."
        )


    # ============================================================
    # 4. Variable specifications
    #
    # IMPORTANT:
    # Order here determines ROW order.
    #
    # Row 0 = 2mT
    # Row 1 = UV / WS10
    # ============================================================
    available_targets = set(
        spat_dist_df["target_var"].dropna().unique()
    )

    plot_specs = []

    # FIRST ROW
    if "2mT" in available_targets:
        plot_specs.append(
            {
                "target_var": "2mT",
                "variable": "2mT",
                "title": "2 m temperature",
                "label": "2mT [K]",
                "cmap": "coolwarm",
            }
        )

    # SECOND ROW
    if "UV" in available_targets:
        plot_specs.append(
            {
                "target_var": "UV",
                "variable": "WS10",
                "title": "10 m wind speed",
                "label": "WS10 [m/s]",
                "cmap": "jet",
            }
        )

    if not plot_specs:
        raise ValueError(
            "Expected target_var values '2mT' and/or 'UV', "
            f"but found {sorted(available_targets)}."
        )


    # ============================================================
    # 5. Figure layout
    #
    # TRANSPOSED relative to previous version:
    #
    # rows    = variables
    # columns = models
    # ============================================================
    n_rows = len(plot_specs)
    n_cols = len(my_models)

    fig, axs = plt.subplots(
        nrows=n_rows,
        ncols=n_cols,
        figsize=(3.7 * n_cols, 4.0 * n_rows),
        squeeze=False,
        constrained_layout=True,
        sharex=True,
        sharey=True,
    )

    if main_title is not None:
        fig.suptitle(
            str(main_title),
            fontsize=14,
        )


    # ============================================================
    # 6. Shared colour ranges
    # ============================================================
    colour_ranges = {}

    for spec in plot_specs:

        subset = spat_dist_df[
            (
                spat_dist_df["target_var"]
                == spec["target_var"]
            )
            &
            (
                spat_dist_df["variable"]
                == spec["variable"]
            )
        ]

        if subset.empty:
            raise ValueError(
                "No data found for "
                f"{spec['target_var']}/"
                f"{spec['variable']}."
            )

        vmin = float(subset["min"].min())
        vmax = float(subset["max"].max())

        # Wind speed must be non-negative
        if spec["variable"] == "WS10":
            vmin = max(0.0, vmin)
            vmax = max(16.0, vmax)

        colour_ranges[spec["variable"]] = (
            vmin,
            vmax,
        )


    # ============================================================
    # 7. Plot
    #
    # Outer loop = VARIABLE ROW
    # Inner loop = MODEL COLUMN
    # ============================================================
    image_handles = {}

    for row, spec in enumerate(plot_specs):

        target_subset = spat_dist_df[
            spat_dist_df["target_var"]
            == spec["target_var"]
        ]

        vmin, vmax = colour_ranges[
            spec["variable"]
        ]

        for col, model_name in enumerate(my_models):

            ax = axs[row, col]

            field_rows = target_subset[
                (
                    target_subset["model"]
                    == model_name
                )
                &
                (
                    target_subset["variable"]
                    == spec["variable"]
                )
            ]

            ax.set_xlim(x_lim)
            ax.set_ylim(y_lim)
            ax.set_aspect("equal")


            # ====================================================
            # Missing data
            # ====================================================
            if field_rows.empty:

                ax.text(
                    0.5,
                    0.5,
                    "No data",
                    transform=ax.transAxes,
                    ha="center",
                    va="center",
                    fontsize=12,
                )

                ax.set_facecolor("0.95")


            # ====================================================
            # Main scalar field
            # ====================================================
            else:

                field = field_rows.iloc[0][
                    "spat_distr"
                ]

                field_map = from_torchtensor_to_xarray(
                    field,
                    target_grid,
                )

                image = field_map.plot.imshow(
                    ax=ax,
                    robust=False,
                    add_colorbar=False,
                    x="lon",
                    y="lat",
                    cmap=spec["cmap"],
                    vmin=vmin,
                    vmax=vmax,
                )

                image_handles[
                    spec["variable"]
                ] = image


                # ================================================
                # UV vectors
                # ================================================
                if spec["target_var"] == "UV":

                    u_rows = target_subset[
                        (
                            target_subset["model"]
                            == model_name
                        )
                        &
                        (
                            target_subset["variable"]
                            == "U10"
                        )
                    ]

                    v_rows = target_subset[
                        (
                            target_subset["model"]
                            == model_name
                        )
                        &
                        (
                            target_subset["variable"]
                            == "V10"
                        )
                    ]

                    if (
                        not u_rows.empty
                        and not v_rows.empty
                    ):

                        u_map = (
                            from_torchtensor_to_xarray(
                                u_rows.iloc[0][
                                    "spat_distr"
                                ],
                                target_grid,
                            )
                        )

                        v_map = (
                            from_torchtensor_to_xarray(
                                v_rows.iloc[0][
                                    "spat_distr"
                                ],
                                target_grid,
                            )
                        )

                        wind_map = xr.merge(
                            [
                                u_map.rename("U10"),
                                v_map.rename("V10"),
                            ],
                            compat="no_conflicts",
                            join="outer",
                            combine_attrs="override",
                        )

                        quiver = (
                            wind_map
                            .thin(12)
                            .plot.quiver(
                                ax=ax,
                                u="U10",
                                v="V10",
                                x="lon",
                                y="lat",
                                scale=200,
                                add_guide=False,
                                color="black",
                                width=0.0022,
                            )
                        )

                        # Put the 10 m/s key only once:
                        # bottom-right wind panel
                        if col == n_cols - 1:

                            ax.quiverkey(
                                quiver,
                                X=0.95,
                                Y=-0.05,
                                U=10,
                                label="10 m/s",
                                labelpos="S",
                                coordinates="axes",
                                fontproperties={
                                    "size": 9
                                },
                            )


            # ====================================================
            # Borders
            # ====================================================
            if gdf_bn is not None:

                gdf_bn.plot(
                    ax=ax,
                    facecolor="none",
                    edgecolor="black",
                    linewidth=0.8,
                    zorder=10,
                )


            # ====================================================
            # Remove axes
            # ====================================================
            ax.set_xlabel("")
            ax.set_ylabel("")

            ax.tick_params(
                left=False,
                bottom=False,
                labelleft=False,
                labelbottom=False,
            )


            # ====================================================
            # COLUMN TITLES = MODELS
            # ====================================================
            if row == 0:

                ax.set_title(
                    model_name,
                    fontsize=12,
                )


            # ====================================================
            # ROW LABELS = VARIABLES
            # ====================================================
            if col == 0:

                ax.set_ylabel(
                    spec["title"],
                    fontsize=12,
                    rotation=90,
                    labelpad=15,
                )

                ax.yaxis.set_label_position("left")


    # ============================================================
    # 8. Colour bars
    #
    # One horizontal colour bar PER ROW
    # ============================================================
    for row, spec in enumerate(plot_specs):

        image = image_handles.get(
            spec["variable"]
        )

        if image is None:
            continue

        cbar = fig.colorbar(
            image,
            ax=axs[row, :].ravel().tolist(),
            location="bottom",
            pad=0.025,
            fraction=0.045,
            aspect=35,
            shrink=0.75,
        )

        cbar.set_label(
            spec["label"],
            fontsize=10,
        )

        cbar.ax.tick_params(
            labelsize=10
        )


    # ============================================================
    # 9. Save
    # ============================================================
    output_directory = Path(output_dir)

    output_directory.mkdir(
        parents=True,
        exist_ok=True,
    )

    safe_title = (
        "snapshot"
        if main_title is None
        else str(main_title)
        .replace(":", "-")
        .replace(" ", "_")
    )

    filename = (
        output_directory
        / f"Fig_snapshots_{safe_title}.jpg"
    )

    fig.savefig(
        filename,
        dpi=300,
        bbox_inches="tight",
    )

    plt.show()
    plt.close(fig)

    print(
        f"Saved snapshot figure: {filename}"
    )

    
def get_target_grid(target_res: str, grid_definition_file):
    coords = get_target_coords(target_res, grid_definition_file)

    return xr.DataArray(
        np.zeros(
            (
                len(coords["y"]),
                len(coords["x"]),
            ),
            dtype=np.float32,
        ),
        coords=coords,
        dims=["y", "x"],
    )


def get_target_coords(target_res: str, grid_definition_file):
    """
    Read low/high resolution grid coordinates from grid_definition.json.
    target_res:
        "high" -> 2 km grid
        "low"  -> 16 km grid
    """

    with open(grid_definition_file, "r") as f:
        grid_def = json.load(f)

    if target_res == "high":
        grid_info = grid_def["highres"]

    elif target_res == "low":
        grid_info = grid_def["lowres"]

    else:
        raise ValueError(
            f"target_res must be 'high' or 'low', got {target_res!r}")

    xmin, ymin, xmax, ymax = grid_info["bounds"]

    height = int(grid_info["height"])
    width = int(grid_info["width"])

    resolution = float(grid_info["resolution_m"])

    # Cell-centre coordinates.
    x = xmin + (np.arange(width) + 0.5) * resolution
    # Raster rows run north -> south.
    y = ymax - (np.arange(height) + 0.5) * resolution
    return {
        "y": y,
        "x": x}


def show_spatial_errors(spat_err_df: pd.DataFrame, target_res, output_dir: str,
                        grid_definition_file, main_title: str = None,
                        minmax_flag: bool = False, borders_file: str = None):
    # Set up the target grid
    target_grid = get_target_grid(
        target_res=target_res,
        grid_definition_file=grid_definition_file,
    )

    # Load borders files if available
    if borders_file:
        gdf_bn = gpd.read_file(borders_file)

    # Count available target vars and models
    my_target_variables = spat_err_df['variable'].unique()
    my_models = spat_err_df['model'].unique()

    # Set up figure
    rig_max = len(my_target_variables)
    col_max = len(my_models)
    fig, axs = plt.subplots(rig_max, col_max, figsize=(7*col_max,7*int(rig_max)), sharey=True, sharex=True, constrained_layout=True)
    if main_title is not None: 
        fig.suptitle(main_title, fontsize=22) 
    labels = {'WS': 'Magnitude Diff. [m/s]',
              '2mT': 'Magnitude Diff. [K]'}    
    cmap_vars = {'2mT':'coolwarm',
                 'WS': 'RdBu_r'}
    # Loop over variables
    for row,tv in enumerate(my_target_variables):
        spat_err_df_tv = spat_err_df[(spat_err_df['variable'] == tv)]
        cmap = cmap_vars[tv]
        # min_value = min(spat_err_df_tv[(spat_err_df_tv['variable'] == var)]['min'])
        # max_value = max(spat_err_df_tv[(spat_err_df_tv['variable'] == var)]['max'])
        # if min_value < 0 and max_value>0:
        #     max_value = max(abs(max_value), abs(min_value))
        #     min_value = -max(abs(max_value), abs(min_value))
        min_value =-3
        max_value = 3
        # Loop over models
        for col, mod in enumerate(my_models):
            axs[row, col].set_xlim([target_grid.coords['x'].min().values,target_grid.coords['x'].max().values])
            axs[row, col].set_ylim([target_grid.coords['y'].min().values,target_grid.coords['y'].max().values])
            plot_tensor = spat_err_df_tv[spat_err_df_tv['model'] == mod]['spat_distr'].values
            map = from_torchtensor_to_xarray(plot_tensor[0], target_grid)
            we = map.plot.imshow(ax=axs[row, col], robust=True, add_colorbar=False, cmap=cmap, vmin = min_value, vmax=max_value)
            # Add borders to the plot
            if borders_file and gdf_bn is not None:
                gdf_bn.plot(
                    ax=axs[row, col],
                    facecolor="none",
                    edgecolor="black",
                    linewidth=0.8,
                    zorder=10,
                )
            # Remove axes ticks and labels
            axs[row, col].get_xaxis().set_visible(False)
            axs[row, col].get_yaxis().set_visible(False)
            # Add min-max info
            if minmax_flag == True:
                mod_min = np.round(spat_err_df_tv[spat_err_df_tv['model'] == mod]['min'].values[0],2)
                mod_max = np.round(spat_err_df_tv[spat_err_df_tv['model'] == mod]['max'].values[0],2)
                tit_add_on = ' [' + str(mod_min) +','+ str(mod_max) + ']'
                tit_all = spat_err_df_tv[spat_err_df_tv['model'] == mod]['model'].values[0] + tit_add_on
                axs[row, col].set_title(tit_all, fontsize=20) 
            else:
                axs[row, col].set_title(spat_err_df_tv[spat_err_df_tv['model'] == mod]['model'].values[0], fontsize=20) 
        # Plot colorbars
        cbar = fig.colorbar(we, ax=axs[row,:].ravel().tolist(), shrink=0.8, pad=0.02)
        cbar.set_label(tv + ' ' + labels[tv], fontsize=20)
        cbar.ax.tick_params(labelsize=18)
    # Plot and save to file
    filename = 'Fig_spatial_distrib_errors.jpg'
    plt.savefig(output_dir + filename, bbox_inches='tight')
    plt.show()
    plt.close()

def show_power_spectra(spectra_df, output_dir: str):
    """Plot RAPSD curves and distributions at selected wavelengths.

    The original DiffScaler implementation used fixed array indices derived
    from the Italian 336-bin spectrum. Belgium has 136 bins, so indices are
    selected dynamically from the wavelength requested for each panel.
    """
    # Set up resources
    wavelength_ticks = [300, 100, 50, 20, 10, 5, 4]

    # Physical wavelengths used for the four lower panels.
    requested_wavelengths_km = [269.0, 20.0, 9.0, 5.0]
    vlines_labels = ['(a)', '(b)', '(c)', '(d)']
    vlines_minmax = {
        '2mT': {'min': [35, 0, -12, -18]},
        'WS': {'min': [28, -5, -16, -22]},
    }
    histtype_list = [
        'stepfilled', 'step', 'step', 'step', 'step',
        'step', 'step', 'step', 'step'
    ]
    vline_length = {'2mT': 13, 'WS': 15}
    ylim = {'2mT': [None, 100], 'WS': [-25, 100]}
    y_units = {'WS': '[m/s]', '2mT': '[C]'}
    x_units = {'WS': 'km', '2mT': 'km'}
    title = {
        'WS': 'RAPSD Kinetic Energy',
        '2mT': 'RAPSD 2-m Temperature',
    }
    tv_name = {'WS': 'KE', '2mT': '2mT'}
    model_to_color = {
        'GAN': 'g',
        'UNET': 'b',
        'Quadratic Interp.': 'r',
        'CERRA': 'k',
        'COSMO-CLM': 'k',
        'AROME': 'k',
        'LDM_res': 'orange',
    }

    my_models = spectra_df['model'].unique()
    my_variables = spectra_df['variable'].unique()

    row_max = len(requested_wavelengths_km) + 1
    col_max = len(my_variables)
    height_ratio = [3] + [1] * (row_max - 1)
    hight_fig = 1.5 * sum(height_ratio)

    fig, axs = plt.subplots(
        row_max,
        col_max,
        sharey=False,
        sharex=False,
        constrained_layout=True,
        gridspec_kw={'height_ratios': height_ratio},
        figsize=(9, hight_fig),
        squeeze=False,
    )

    for col, tv in enumerate(my_variables):
        # Use the first available row for this variable to identify the
        # nearest Belgium frequency bin for every requested wavelength.
        variable_rows = spectra_df[spectra_df['variable'] == tv]
        if variable_rows.empty:
            continue

        reference_freq = np.asarray(
            variable_rows.iloc[0]['fft_freq'], dtype=float
        )

        valid = np.isfinite(reference_freq) & (reference_freq > 0)
        valid_indices = np.flatnonzero(valid)
        positive_freq = reference_freq[valid]

        if positive_freq.size == 0:
            raise ValueError(
                f"No positive finite FFT frequencies found for {tv}."
            )

        selected_indices = []
        selected_wavelengths = []

        for requested_wavelength in requested_wavelengths_km:
            target_frequency = 1.0 / requested_wavelength
            local_index = int(
                np.argmin(np.abs(positive_freq - target_frequency))
            )
            original_index = int(valid_indices[local_index])
            selected_indices.append(original_index)
            selected_wavelengths.append(
                1.0 / reference_freq[original_index]
            )

        print(f"{tv} selected spectrum bins:")
        for requested, selected, index in zip(
            requested_wavelengths_km,
            selected_wavelengths,
            selected_indices,
        ):
            print(
                f"  requested {requested:6.1f} km -> "
                f"nearest {selected:8.3f} km, index {index}"
            )

        for row in range(row_max):
            ax = axs[row, col]

            for mod_idx, mod in enumerate(my_models):
                sp_i = spectra_df[
                    (spectra_df['variable'] == tv)
                    & (spectra_df['model'] == mod)
                ].reset_index(drop=True)

                if sp_i.empty:
                    continue

                col_i = model_to_color.get(mod, 'tab:purple')

                if mod in {'CERRA', 'COSMO-CLM', 'AROME'}:
                    lw = 2.5
                    face_col = 'gray'
                else:
                    lw = 1
                    face_col = col_i

                fft_freq = np.asarray(sp_i.loc[0, 'fft_freq'], dtype=float)
                spectra = np.asarray(sp_i.loc[0, 'spectra'], dtype=float)

                if spectra.ndim != 2:
                    raise ValueError(
                        f"Expected spectra with shape (time, frequency), "
                        f"received {spectra.shape} for {mod}/{tv}."
                    )

                if spectra.shape[1] != fft_freq.size:
                    raise ValueError(
                        f"Spectrum/frequency mismatch for {mod}/{tv}: "
                        f"{spectra.shape[1]} versus {fft_freq.size}."
                    )

                if row == 0:
                    plot_spectrum1d(
                        fft_freq,
                        spectra.mean(axis=0),
                        x_units=x_units[tv],
                        y_units=y_units[tv],
                        color=col_i,
                        wavelength_ticks=wavelength_ticks,
                        lw=lw,
                        label=mod,
                        ax=ax,
                    )

                    ax.set_title(title[tv])
                    ax.set_xlim(
                        10 * np.log10(0.003),
                        10 * np.log10(0.26),
                    )
                    ax.set_ylim(
                        top=ylim[tv][1],
                        bottom=ylim[tv][0],
                    )

                    # Draw each wavelength marker only once, rather than once
                    # for every model line.
                    if mod_idx == 0:
                        for index, label, vline_min in zip(
                            selected_indices,
                            vlines_labels,
                            vlines_minmax[tv]['min'],
                        ):
                            x_position = 10 * np.log10(fft_freq[index])
                            ax.vlines(
                                x_position,
                                vline_min,
                                vline_min + vline_length[tv],
                                color='gray',
                                linestyle='-',
                                lw=1,
                            )
                            ax.annotate(
                                label,
                                (
                                    x_position,
                                    vline_min + vline_length[tv],
                                ),
                                fontsize=10,
                                color='gray',
                            )

                else:
                    spectrum_index = selected_indices[row - 1]
                    selected_wavelength = selected_wavelengths[row - 1]

                    ax.hist(
                        10 * np.log10(
                            spectra[:, spectrum_index] + 1e-8
                        ),
                        bins=40,
                        label=mod,
                        color=face_col,
                        histtype=histtype_list[
                            min(mod_idx, len(histtype_list) - 1)
                        ],
                        edgecolor=col_i,
                    )

                    ax.set_title(
                        f'({chr(97 + row - 1)}) {tv_name[tv]} '
                        f'Frequency Distribution @'
                        f'{selected_wavelength:.1f} km',
                        fontsize=8,
                    )
                    ax.set_ylim(bottom=0)
                    ax.set_ylabel('Count', fontsize=9)

                    if row == row_max - 1:
                        power_units = (
                            rf"$10log_{{10}}(\frac{{{y_units[tv]}^2}}"
                            rf"{{{x_units[tv]}}})$"
                        )
                        ax.set_xlabel(
                            f'Power {power_units}',
                            fontsize=9,
                        )

            if row == 0:
                ax.legend()

            ax.grid()

    filename = 'Fig_power_spectra.jpg'
    plt.savefig(output_dir + filename, bbox_inches='tight')
    plt.show()
    plt.close()

def show_freq_distrib(freq_df, output_dir: str):
    # Set up resources
    nr_zoom = 2
    xlim = {'2mT': [10,27],
            'WS': [-1,11]}
    ylim = {'2mT': [18,18.6],
            'WS': [14.5,17.5]}

    units = {'WS': 'm/s',
            '2mT': '$^\circ$C'} 
    title = {'WS': '10-m Wind Speed',
            '2mT': '2-m Temperature'}
    model_to_color = {'GAN': 'g',
                        'UNET': 'b',
                        'Quadratic Interp.': 'r',
                        'CERRA': 'k',
                        'LDM_res': 'orange'}
    # Count available target vars and models
    my_models = freq_df['model'].unique()
    my_variables = freq_df['variable'].unique()
    # Set up figure
    row_max = nr_zoom
    col_max = len(my_variables)
    height_ratio = [1] * row_max
    height_ratio[0] = 2
    hight_fig = 2.25 * sum(height_ratio)
    fig, axs = plt.subplots(row_max, col_max, sharey=False, sharex=False, constrained_layout=True,
                            gridspec_kw = {'height_ratios':height_ratio}, figsize=(9,hight_fig))
    # Loop over variables
    for col,tv in enumerate(my_variables):
        # Loop over rows
        for row in range(row_max):
            # Loop over models
            for mod in my_models:
                col_i = model_to_color[mod]
                freq_i = freq_df[(freq_df['variable'] == tv) & (freq_df['model'] == mod)]
                ax = axs[row,col]
                if mod == 'CERRA':
                    lw=2.5
                else:
                    lw=1
                ax.plot(freq_i['x_s'], np.log(freq_i['freq_distr'].astype(np.float32)), color=col_i, linewidth=lw, label=mod)
                ax.set_xlabel(f"[{units[tv]}]")
                ax.set_ylabel(f"Log(freq distrib)")
                if row == 0:
                    legend = ax.legend()
                    title_prefix = ''
                    # Create a Rectangle patch
                    rect = patches.Rectangle((xlim[tv][0], ylim[tv][0]), xlim[tv][1]-xlim[tv][0], ylim[tv][1]-ylim[tv][0],
                                            linestyle='--', linewidth=2,edgecolor='gray', facecolor='none')
                    ax.add_patch(rect)
                else:
                    title_prefix = 'Zoom-in: '
                    ax.set_xlim(xlim[tv][0],xlim[tv][1])
                    ax.set_ylim(bottom=ylim[tv][0], top=ylim[tv][1])
                ax.set_title(title_prefix + title[tv])
                ax.grid()
    # Plot and save to file
    filename = 'Fig_freq_distrib.jpg'
    plt.savefig(output_dir + filename, bbox_inches='tight')
    plt.show()
    plt.close()

def show_metrics(metrics, output_dir):
    # Set up plotting resources
    box_palette = {'Quadratic Interp.': 'r',
                'UNET':'b',
                'GAN': 'g',
                'VAE_res': 'pink',
                'LDM_res': 'orange'}
    y_ref = [0,0,1,1,0,0,1,1]
    # Plot boxplots
    sns.set_theme(font_scale=1.5, style="whitegrid")
    g = sns.catplot(data=metrics, kind='box', x="model", y="value", col="metric", row='var', hue='model', native_scale=True, sharey=False, margin_titles=True, palette=box_palette, showmeans=True,
                    meanprops={'marker':'v','markerfacecolor':'w','markeredgecolor':'black','markersize':'8'})
    for i,ax in enumerate(g.axes.flat):
        for label in ax.get_xticklabels():
            label.set_rotation(90)
        ax.axline((0, y_ref[i]), slope=0, linestyle='--', color='gray', linewidth=3)
        ax.set(xlabel=None)
    g._legend.remove()
    # Save to file
    g.savefig(output_dir + 'Fig_metrics.jpg')
