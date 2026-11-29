''''
This module contains the GeoChimProcessor class, which is responsible for processing geochemical data. It provides methods for data cleaning, normalization, and analysis. 
The class has clear path starts from:
   loading the data,
   describe the data,
   keep the important columns,
   keep elements of interest (pathfinders for the target commodity),
   visualize and clip to study area,
   Deal with text data,
   convert data types and unit (_PPM),
   drop duplicates,
   drop columns and rows with specific percentage of missing values,
   deal with missing values and BDL,
   data imputation,
   data normalization and transformation,
   stasictical analysis, and visulization.
       if the location of single or multiple commidity available:
          calculate the distance between the sample and the deposit,
          define geochemical core, halo, and background,
          calculate the enrichment rate,
          calculate the feature importance which help see the contribution of each element to the classification model
          finally compare the enrichment rate, PCA, FI
    if want to produce single element feature maps
        then use IDW of Log transformed data
    else if want to produce multi-element feature maps
        then use other compusional method such CLT, ILT, .. etc
        compute the PCA for the transformed data and produce the PCA feature maps
    finally produce the final GPKG file with all the processed data and results

Note: this workflow was produce and collected from different Github repositories and papers, and I tried to combine them in one workflow to make it easy for the user to use it.

Author: Abdallah M. Mohamed Taha
Date: 2026-10-29
'''

import os
import logging
import numpy as np
import pandas as pd
import geopandas as gpd
from scipy import stats
import re
from pathlib import Path
import matplotlib.pyplot as plt
from typing import Optional, List, Dict, Tuple, Union
from datetime import datetime
import seaborn as sns
from mpl_toolkits.axes_grid1 import make_axes_locatable
from scipy.spatial import cKDTree
from osgeo import gdal, osr, ogr
from shapely.geometry import Point
from sklearn.decomposition import PCA
from shapely import contains_xy, get_y, get_x

def dms_to_decimal(x):
    if pd.isna(x):
        return None
    if isinstance(x, (int, float)):
        return float(x)
    s = str(x).strip()
    # Plain decimal string -> float
    try:
        return float(s)
    except ValueError:
        pass
    # ... parse DMS with regex / split on °'" and hemisphere ...

    x = str(x).strip().upper().replace('´', "'").replace('˝', '"')
    direction = x[-1] if x[-1] in 'NSEW' else None
    x = x.rstrip('NSEW').strip()

    d, m, s = re.split(r'[°\'"]+', x)[:3]
    value = float(d) + float(m)/60 + float(s)/3600

    if direction in ['S', 'W']:
        value = -value

    return value

# Matches things like: 40°26'46"N  |  40 26 46 N  |  40.5°  |  -122° 25'  W
_DMS_PATTERN = re.compile(
    r"""^\s*
        -?\d{1,3}(?:\.\d+)?      # degrees
        (?:\s*[°d]\s*|\s+)        # degree separator
        (?:\d{1,2}(?:\.\d+)?\s*['m]\s*)?   # optional minutes
        (?:\d{1,2}(?:\.\d+)?\s*(?:"|''|s)\s*)?  # optional seconds
        [NSEW]?\s*$""",
    re.IGNORECASE | re.VERBOSE,
)
_BACKGROUND_KM = 7
_MIN_BG_SAMPLES = 30

def looks_like_dms(series: pd.Series) -> bool:
    """Heuristic: does this column mostly contain DMS-style strings?"""
    non_null = series.dropna().astype(str).str.strip()
    if non_null.empty:
        return False
    # Sample up to 100 values for speed on big frames
    sample = non_null.head(100)
    hits = sample.str.match(_DMS_PATTERN).sum()
    # Treat as DMS if the majority match AND at least one contains a
    # degree/minute/second marker or hemisphere letter.
    marker = sample.str.contains(r"[°'\"dmsNSEW]", case=False, regex=True).any()
    return marker and hits / len(sample) >= 0.8

def gdf_to_xy(gdf) -> np.ndarray:
    """(N, 2) metre coordinates from a gdf already in a projected CRS."""
    if not gdf.crs or not gdf.crs.is_projected:
        raise ValueError(f"gdf must be in a projected CRS; got {gdf.crs}")
    x = get_x(gdf.geometry.values)
    y =  get_y(gdf.geometry.values)
    return np.column_stack((x,y))

def _col(df: pd.DataFrame, *candidates) -> Optional[str]:
    for c in candidates:
        if c in df.columns:
            return c
    return None

def _mask_sentinel(series: pd.Series) -> pd.Series:
    """Replace negative sentinel values (below detection) with NaN."""
    return series.where(series > 0, other=np.nan)

def _robust_background_median(
    bg_series: pd.Series,
    global_series: pd.Series,
    min_samples: int = 30,
    return_outlier_count: bool = False,
) -> "Optional[float] | tuple[Optional[float], int]":
    """
    Compute a robust background median for a geochemical element.

    Strategy
    --------
    1. Remove sentinel values (≤ 0) from the background series.
    2. If fewer than `min_samples` valid values remain, fall back to the
       global series (all NGS samples, sentinel-masked).
    3. Apply IQR fencing (Tukey): values > Q3 + 3*IQR are clipped to that
       fence, reducing the influence of extreme outliers.
    4. Return the median of the fenced series.

    Using IQR-based winsorization rather than raw median ensures that a
    small number of extreme outliers in the background pool (as seen for
    AG, AU, CD) do not inflate the background estimate.

    Parameters
    ----------
    return_outlier_count : bool
        If True, return (median, n_clipped) where n_clipped is the number
        of values that were above the outer fence and got clipped.
    """
    bg_clean = _mask_sentinel(bg_series).dropna()
    if len(bg_clean) < min_samples:
        bg_clean = _mask_sentinel(global_series).dropna()
    if len(bg_clean) < 5:
        return (None, 0) if return_outlier_count else None
    q1, q3 = float(bg_clean.quantile(0.25)), float(bg_clean.quantile(0.75))
    iqr = q3 - q1
    upper_fence = q3 + 3.0 * iqr   # outer fence (Tukey)
    n_clipped = int((bg_clean > upper_fence).sum())
    fenced = bg_clean.clip(upper=upper_fence)
    med = float(fenced.median())
    result = med if med > 0 else None
    return (result, n_clipped) if return_outlier_count else result

class GeoChimProcessor:
    def __init__(self, data_dir: Path, output_dir: Path):
        self.data_dir = data_dir
        self.output_dir = output_dir / "processed"
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.logger = logging.getLogger(__name__)
        self.logger.setLevel(logging.INFO)
        handler = logging.StreamHandler()
        formatter = logging.Formatter('%(asctime)s - %(levelname)s - %(message)s')
        handler.setFormatter(formatter)
        self.logger.addHandler(handler)
        self.report = []  # Initialize an empty report list to store processing steps and results
        self.data_length = None  # Initialize data_length to None
        self.col_num = None # Initialize the length of columns to None
        self._elem = []

    def element_col(self, gdf: gpd.GeoDataFrame) -> List[str]:
        """Identify geochemical element columns in the GeoDataFrame."""
        element_cols = [col for col in gdf.columns
                        if col not in ['geometry']
        ]
        self._elem = element_cols
        return element_cols

    def load_data_csv(self, filename: str) -> pd.DataFrame:
        """Load data from a CSV file."""
        file_path = self.data_dir / filename
        self.logger.info(f"Loading data from {file_path}")
        df = pd.read_csv(file_path)
        self.data_length = len(df)
        coordinate_names = {
            "lat": "LAT",
            "latitude": "LAT",
            "lon": "LONG",
            "long": "LONG",
            "longitude": "LONG",
            "x": "LONG",
            "y": "LAT"
        }

        rename_dict = {}

        for col in df.columns:
            normalized = col.strip().lower()

            if normalized in coordinate_names:
                rename_dict[col] = coordinate_names[normalized]

        df.rename(columns=rename_dict, inplace=True)

        if rename_dict:
            self.logger.info(
                f"Standardized coordinate columns: {rename_dict}"
            )
        else:
            self.logger.info("No latitude/longitude columns found.")

        """""
        Drops rows where LAT or LONG is NaN first, so downstream processing
        only sees complete coordinate pairs.
        """
        coord_cols = [c for c in ('LAT', 'LONG') if c in df.columns]

        missing = [c for c in ('LAT', 'LONG') if c not in df.columns]
        for c in missing:
            self.logger.warning(f"{c} column not found in DataFrame.")

        # Drop rows where any present coordinate column is NaN.
        if coord_cols:
            before = len(df)
            df = df.dropna(subset=coord_cols).reset_index(drop=True)
            dropped = before - len(df)
            if dropped:
                self.logger.info(
                    f"Dropped {dropped} row(s) with missing "
                    f"{'/'.join(coord_cols)} values."
                )

        return df

    def check_and_convert_coordinates(self, df: pd.DataFrame) -> pd.DataFrame:
        """Check and convert coordinate columns to decimal degrees if necessary."""
        # for col in ['LAT', 'LONG']:
        #     if col in df.columns:
        #         if df[col].dtype == object:
        #             self.logger.info(f"Converting {col} from DMS to decimal degrees.")
        #             df[col] = df[col].apply(dms_to_decimal)
        #         else:
        #             self.logger.info(f"{col} is already in decimal degrees.")
        #     else:
        #         self.logger.warning(f"{col} column not found in DataFrame.")
        for col in ['LAT', 'LONG']:
            if col not in df.columns:
                self.logger.warning(f"{col} column not found in DataFrame.")
                continue

            # Numeric dtypes are unambiguously decimal already.
            if pd.api.types.is_numeric_dtype(df[col]):
                self.logger.info(
                    f"{col} is already numeric (decimal degrees); no conversion needed."
                )
                continue

            # Object / string column: decide based on the actual values.
            if looks_like_dms(df[col]):
                self.logger.info(f"Converting {col} from DMS to decimal degrees.")
                df[col] = df[col].apply(dms_to_decimal)
            else:
                self.logger.info(
                    f"{col} appears to already be in decimal degrees; no conversion needed."
                )
                # Optional: coerce strings-of-numbers to float
                # df[col] = pd.to_numeric(df[col], errors='coerce')

        return df

    def csv_to_geodataframe(self, df: pd.DataFrame, str, crs_: str = "EPSG:4326") -> gpd.GeoDataFrame:
        """Convert a DataFrame to a GeoDataFrame and save as a shapefile."""
        if 'LAT' not in df.columns or 'LONG' not in df.columns:
            self.logger.error("DataFrame must contain 'LAT' and 'LONG' columns.")
            raise ValueError("Missing 'LAT' or 'LONG' columns.")

        output_path = self.output_dir / 'geochemical_data.gpkg'

        gdf = gpd.GeoDataFrame(
            df,
            geometry=gpd.points_from_xy(df['LONG'], df['LAT']),
            crs= crs_
        )
        gdf.to_file(output_path, driver='GPKG')
        self.logger.info(f"Saved GeoDataFrame to {output_path}")
        return gdf

    def load_data_gpkg(self, gpkg_filename: str, layer_name: str) -> gpd.GeoDataFrame:
        """Load data from a GeoPackage layer."""
        self.logger.info(f"Loading data from {gpkg_filename}, layer: {layer_name}")
        gdf = gpd.read_file(self.data_dir / gpkg_filename, layer=layer_name)
        self.data_length = len(gdf)
        return gdf

    def load_data_shapefile(self, shapefile_filename: str) -> gpd.GeoDataFrame:
        """Load data from a shapefile."""
        self.logger.info(f"Loading data from shapefile: {shapefile_filename}")
        gdf = gpd.read_file(self.data_dir / shapefile_filename)
        self.data_length = len(gdf)
        return gdf
   

    def check_elements_units(self, gdf: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
        """Standardize geochemical element columns to ppm and retain spatial fields."""

        ELEMENTS = {
            'AU', 'AG', 'CU', 'PB', 'ZN', 'MO', 'W', 'SN', 'NI', 'CO',
            'CR', 'MN', 'FE', 'AL', 'MG', 'CA', 'NA', 'K', 'TI', 'V',
            'AS', 'SB', 'BI', 'HG', 'SE', 'TE', 'BA', 'SR', 'U', 'TH',
            'BE', 'CD', 'CS', 'GA', 'GE', 'LI', 'NB', 'RB', 'SC', 'TA',
            'TL', 'Y', 'ZR', 'LA', 'CE', 'ND', 'SM', 'EU', 'DY', 'YB',
            'LU', 'PR', 'TB', 'SI'
        }

        # Conversion factors to ppm
        UNIT_FACTORS = {
            'PPM': 1.0,
            'PPB': 0.001,
            'PPT': 1e-6,
            'PCT': 10000.0,
            '%': 10000.0,
            'WT%': 10000.0,
            'MG/KG': 1.0,
            'UG/G': 1.0,
            'UG/KG': 0.001,
            'MG/G': 1000.0,
            'G/KG': 1000.0,
            'G/T': 1.0,
        }

        self.logger.info("Checking element columns and their units.")
        self.report += ["", "-" * 100]
        self.report.append("Checking element columns and their units.")
        self.report += ["-" * 100]

        # Identify element columns and their unit suffixes.
        element_cols = {}

        for col in gdf.columns:
            name = str(col).strip().upper()

            # Match the element symbol and optional unit suffix.
            match = re.fullmatch(
                    r'([A-Z]{1,2})\s*(?:\(\s*(PPM|PPB|PPT|PCT|WT%|MG/KG|UG/G|'
                    r'UG/KG|MG/G|G/KG|G/T|AA|ICP|XRF|%)\s*\)|'
                    r'[_\s-]*(PPM|PPB|PPT|PCT|WT%|MG/KG|UG/G|UG/KG|MG/G|'
                    r'G/KG|G/T|AA|ICP|XRF|%))?',
                    name
                )

            if match and match.group(1) in ELEMENTS:
                element = match.group(1)
                unit = match.group(2) or match.group(3)

                element_cols[col] = (element, unit)

        if not element_cols:
            msg = "No recognized geochemical element columns found."
            self.logger.warning(msg)
            self.report.append(msg)
            return gdf.copy()

        # Determine which units are present.
        units_found = {
            unit for _, unit in element_cols.values()
            if unit is not None
        }

        unit_found_cols = [
            col for col, (_, unit) in element_cols.items()
            if unit is not None
        ]

        missing_units = [
            col for col, (_, unit) in element_cols.items()
            if unit is None
        ]

        # Counts
        total_elements = len(element_cols)
        detected_count = len(unit_found_cols)
        missing_count = len(missing_units)

        # Report
        summary = (
            f"Total element columns ({total_elements}): "
            f"Detected units ({detected_count}, percentage: {detected_count/total_elements*100:.2f}%): "
            f"Missing units ({missing_count}, percentage: {missing_count/total_elements*100:.2f}%): "
        )

        self.logger.info(summary)
        self.report.append(summary)

        # Preserve spatial columns and identified element columns only.
        # spatial_cols = [
        #     col for col in gdf.columns
        #     if str(col).strip().upper() in {'GEOMETRY', 'LONG', 'LAT'}
        # ]
        spatial_cols = [
            col for col in gdf.columns
            if str(col).strip().upper() in {'GEOMETRY'}
        ]

        result_cols = spatial_cols + list(element_cols.keys())
        result = gdf[result_cols].copy()

        # If no columns have units, assume all elements share one unit.
        # The actual unit must be confirmed before assigning ppm.


        # Mixed labelled and unlabelled columns cannot safely be converted
        # without knowing the units of the unlabelled columns.
        if missing_units:
            msg = (
                f"Some element columns have no unit suffix: {missing_units}. "
                "Conversion was not performed because their units are unknown."
            )
            self.logger.warning(msg)
            self.report.append(msg)
        
        rename_map = {}

        if units_found:

            for col, (element, unit) in element_cols.items():

                if unit is None:
                    msg = (
                        f"{col}: unit suffix missing; conversion skipped "
                        "because the unit cannot be determined."
                    )
                    self.logger.warning(msg)
                    self.report.append(msg)
                    continue

                if unit in {'AA', 'ICP', 'XRF'}:
                    msg = (
                        f"{col}: {unit} indicates an analytical method, not a "
                        "concentration unit. Conversion requires additional metadata."
                    )
                    self.logger.warning(msg)
                    self.report.append(msg)
                    continue

                factor = UNIT_FACTORS.get(unit)

                if factor is None:
                    msg = f"{col}: unsupported unit {unit}; conversion skipped."
                    self.logger.warning(msg)
                    self.report.append(msg)
                    continue

                # Convert values to ppm
                result[col] = (
                    pd.to_numeric(result[col], errors='coerce') * factor
                )

                # Rename successfully converted column
                rename_map[col] = f"{element}_PPM"

                msg = (
                    f"{col}: converted from {unit} to ppm "
                    f"(factor={factor}); renamed to {element}_PPM."
                )
                self.logger.info(msg)
                self.report.append(msg)

            result = result.rename(columns=rename_map)

        else:
            # No unit suffixes found anywhere
            msg = (
                "No unit suffixes detected. Assuming all element columns share "
                "a common unit. Confirm that the original unit is ppm before "
                "assigning the _PPM suffix."
            )
            self.logger.warning(msg)
            self.report.append(msg)

            result = result.rename(columns={
                col: f"{element}_PPM"
                for col, (element, unit) in element_cols.items()
            })

        msg = "Element-unit checking and conversion completed."
        self.logger.info(msg)
        self.report.append(msg)

        results_clean = self.element_col(result)
        self.col_num = len(results_clean)

        return result

    def keep_data_within_study_area(self, 
                                    gdf: gpd.GeoDataFrame, 
                                    study_area_gdf: gpd.GeoDataFrame,
                                    save: bool = False
                                    ) -> gpd.GeoDataFrame:
        """Clip data points to the study area and plot before/after maps."""

        self.logger.info("Clipping data to study area.")
        study_area_gdf = gpd.read_file(study_area_gdf)

        # Ensure both layers use the same CRS
        if gdf.crs != study_area_gdf.crs:
            study_area_gdf = study_area_gdf.to_crs(gdf.crs)

        clipped_gdf = gpd.clip(gdf, study_area_gdf)

        msg = (
            f"Clipping data within study area: {len(gdf)} original samples, "
            f"{len(clipped_gdf)} samples retained, "
            f"{len(gdf) - len(clipped_gdf)} samples removed."
        )
        self.report += ["", "-" * 100]
        self.logger.info(msg)
        # self.report.append(step)
        self.report.append(msg)

        if save:
            output_path = self.output_dir / "clipped_geochemical_data.gpkg"
            clipped_gdf.to_file(output_path, driver='GPKG')
            self.logger.info(f"Saved clipped GeoDataFrame to {output_path}")

        # Create two side-by-side maps
        fig, axes = plt.subplots(1, 2, figsize=(16, 8))
        
        # Get bounds of both datasets
        minx_gdf, miny_gdf, maxx_gdf, maxy_gdf = gdf.total_bounds
        minx_study, miny_study, maxx_study, maxy_study = study_area_gdf.total_bounds

        # Calculate overlapping extent
        minx = min(minx_study, minx_gdf)
        miny = min(miny_study, miny_gdf)
        maxx = max(maxx_study, maxx_gdf)
        maxy = max(maxy_study, maxy_gdf)

        # Add a small margin
        x_margin = (maxx - minx) * 0.05
        y_margin = (maxy - miny) * 0.05

        # Figure 1: All samples and study area
        study_area_gdf.boundary.plot(
            ax=axes[0],
            color="black",
            linewidth=1.2
        )

        gdf.plot(
            ax=axes[0],
            color="steelblue",
            markersize=8,
            alpha=0.7
        )

        axes[0].set_title(f"Original Samples ({len(gdf)})")
        axes[0].set_xlim(minx - x_margin, maxx + x_margin)
        axes[0].set_ylim(miny - y_margin, maxy + y_margin)
        axes[0].set_aspect("equal")
        axes[0].set_axis_off()

        # Figure 2: Clipped samples within the study area
        study_area_gdf.boundary.plot(
            ax=axes[1],
            color="black",
            linewidth=1.2
        )

        clipped_gdf.plot(
            ax=axes[1],
            color="forestgreen",
            markersize=8,
            alpha=0.7
        )

        axes[1].set_title(f"Clipped Samples ({len(clipped_gdf)})")
        axes[1].set_xlim(minx - x_margin, maxx + x_margin)
        axes[1].set_ylim(miny - y_margin, maxy + y_margin)
        axes[1].set_aspect("equal")
        axes[1].set_axis_off()

        plt.tight_layout()
        
        plt.savefig(
            self.output_dir / "clipped_samples_map.png",
            dpi=300,
            bbox_inches='tight'
        )
        # plt.show()
        plt.close()


        return clipped_gdf
    
    def remove_duplicates(
        self, 
        gdf: gpd.GeoDataFrame,
        subset: Optional[List[str]] = None,
        keep: str = 'first'
    ) -> gpd.GeoDataFrame:
        """
        Remove duplicate records.
        
        Parameters
        ----------
        gdf : GeoDataFrame
            Input data
        subset : list, optional
            Columns to consider for duplicates
        keep : str
            Which duplicates to keep ('first', 'last', False)
            
        Returns
        -------
        GeoDataFrame
            Deduplicated data
        """
        n_before = len(gdf)
        
        if subset is None:
            # Check for exact duplicate coordinates
            gdf_clean = gdf.copy()
            gdf_clean['_x'] = gdf_clean.geometry.x
            gdf_clean['_y'] = gdf_clean.geometry.y
            gdf_clean = gdf_clean.drop_duplicates(subset=['_x', '_y'], keep=keep)
            gdf_clean = gdf_clean.drop(columns=['_x', '_y'])
        else:
            gdf_clean = gdf.drop_duplicates(subset=subset, keep=keep)
        
        n_removed = n_before - len(gdf_clean)
        msg = ["","-" * 100,
               ""
                f"Removed {n_removed} duplicate records ({n_removed/n_before*100:.1f}%)"
                f" from {n_before} original records."
               ]
        msg = "\n".join(msg)
        self.logger.info(msg)
        self.report.append(msg)
        
        return gdf_clean

    def check_data_quality(self, gdf: gpd.GeoDataFrame) -> Dict:
        """
        Generate comprehensive data quality report.
        
        Parameters
        ----------
        gdf : GeoDataFrame
            Input geodataframe
            
        Returns
        -------
        dict
            Quality metrics
        """
        self.logger.info("Generating data quality report...")


        ele_col = self.element_col(gdf)
 

        self.report += ["", "-" * 100, "Data quality and statistics"]


        self.report += ["-"*100,
                "ELEMENT STATISTICS  (sorted by data completeness)",
                "  Mean/Median/Std computed on valid (non-missing, non-sentinel) values.",
                "  P95 = 95th percentile (proxy for high-anomaly threshold).",
                "-"*100,
                f"{'Element':10s} {'N':>8s} {'%complete':>10s} "
                f"{'Zeros (BDL)':>12s} "
                f"{'Mean':>12s} {'Median':>12s} {'Std':>12s} {'P95':>12s} {'Max':>12s}",
                "-"*100]

        for col in ele_col:
            data = gdf[col].dropna()
            pos  = data[data > 0]
            zeros = (data == 0).sum()
            if len(pos) == 0:
                continue
            elem = col.replace('_ppm', '')
            pct  = len(data) / len(gdf) * 100
            self.report.append(
                f"{elem:10s} {len(data):8,} {pct:10.1f}%"
                f" {zeros:12,} "
                f" {pos.mean():12.4f} {pos.median():12.4f}"
                f" {pos.std():12.4f} {pos.quantile(0.95):12.4f} {pos.max():12.4f}"
            )

        self.report += ["", "-"*100,
                    "ANOMALY SUMMARY  (> mean + 2σ on positive values)",
                    "  Anomalies are samples with unusually high concentrations — potential",
                    "  geochemical halos around ore deposits.",
                    "-"*100]
        for col in ele_col:
            data = gdf[col].dropna()
            pos  = data[data > 0]
            if len(pos) < 10:
                continue
            thresh = pos.mean() + 2 * pos.std()
            n_anom = (pos > thresh).sum()
            elem   = col.replace('_ppm', '')
            self.report.append(
                f"  {elem:10s}: {n_anom:6,} anomalies  "
                f"({n_anom/len(pos)*100:5.2f}%)  threshold = {thresh:.4f} ppm"
            )

        self.logger.info("Data quality report generated.")


    def keep_withPercentage(self, gdf: gpd.GeoDataFrame, perc: float) -> gpd.GeoDataFrame:
        """Keep only the specified important columns."""
        len_before = len(gdf)
        col_len = gdf.shape[1]
        df_clean = gdf.dropna(thresh=gdf.shape[0] * perc, axis=1)
        df_clean = df_clean.dropna(thresh=gdf.shape[1] * perc, axis=0)
        len_after = len(df_clean)
        col_len_after = df_clean.shape[1]
        msg = (
            f"Removed {len_before - len_after} records ({(len_before - len_after)/len_before*100:.2f}%) due to missing values exceeding {perc*100:.1f}% threshold."
        )
        msg_ = (
            f"Removed {col_len - col_len_after} columns ({(col_len - col_len_after)/col_len*100:.2f}%) due to missing values exceeding {perc*100:.1f}% threshold."
        )
        self.logger.info(msg)
        self.logger.info(msg_)
        self.report.append(msg)
        self.report.append(msg_)

        return df_clean

    def filter_elements_of_interest(self, gdf: gpd.GeoDataFrame, commidity: str) -> gpd.GeoDataFrame:
        """Filter the GeoDataFrame to keep only the elements of interest."""
        COMMODITY_ELEMENTS: Dict[str, List[str]] = {
        # ── 1. Gold ──────────────────────────────────────────────────────────────
        "Gold":               ["AU", "AS", "SB", "HG", "AG", "TL", "BI", "TE",
                            "SE", "MN", "BA", "F", "CO", "NI", "CR"],

        # ── 2. Copper ────────────────────────────────────────────────────────────
        "Copper":             ["CU", "MO", "AU", "AG", "ZN", "PB", "AS", "BI",
                            "SE", "CO", "NI", "FE", "BA", "MN"],

        # ── 3. Iron ──────────────────────────────────────────────────────────────
        "Iron":               ["FE", "MN", "TI", "V", "CR", "NI", "CO", "P",
                            "SI", "AL", "CA", "MG"],

        # ── 4. Uranium ───────────────────────────────────────────────────────────
        "Uranium":            ["U", "TH", "V", "MO", "SE", "AS", "P", "F",
                            "BI", "PB", "CU", "ZN", "CO", "BA", "RN"],

        # ── 5. Silver ────────────────────────────────────────────────────────────
        "Silver":             ["AG", "AU", "PB", "ZN", "CU", "AS", "SB", "HG",
                            "BI", "TL", "CD", "MN", "BA"],

        # ── 6. Lead ──────────────────────────────────────────────────────────────
        "Lead":               ["PB", "ZN", "AG", "CD", "AS", "SB", "TL", "HG",
                            "BA", "MN", "CU", "BI", "GA"],

        # ── 7. Manganese ─────────────────────────────────────────────────────────
        "Manganese":          ["MN", "FE", "BA", "CO", "NI", "ZN", "CU", "PB",
                            "AS", "V", "CR"],

        # ── 8. Chromium ──────────────────────────────────────────────────────────
        "Chromium":           ["CR", "NI", "CO", "FE", "MN", "V", "TI", "MG",
                            "PGE", "CU"],

        # ── 9. Tungsten ──────────────────────────────────────────────────────────
        "Tungsten":           ["W", "MO", "SN", "BI", "AS", "F", "CU", "PB",
                            "ZN", "AG", "AU", "BE", "NB"],

        # ── 10. Mercury ──────────────────────────────────────────────────────────
        "Mercury":            ["HG", "AS", "SB", "TL", "SE", "BI", "AU", "AG",
                            "BA", "F", "CU"],

        # ── 13. Barium-Barite ────────────────────────────────────────────────────
        "Barium-Barite":      ["BA", "SR", "PB", "ZN", "F", "AS", "HG", "MN",
                            "AG", "CU"],

        # ── 14. Aluminum ─────────────────────────────────────────────────────────
        "Aluminum":           ["AL", "GA", "GE", "V", "TI", "FE", "SI", "MG",
                            "CR", "NI", "ZN", "CU"],

        # ── 15. Zinc ─────────────────────────────────────────────────────────────
        "Zinc":               ["ZN", "PB", "CD", "AG", "MN", "BA", "AS", "SB",
                            "IN", "GA", "GE", "CU", "HG"],

        # ── 16. Phosphorus-Phosphates ─────────────────────────────────────────────
        "Phosphorus-Phosphates": ["P", "U", "TH", "F", "CE", "LA", "ND", "Y",
                                "SR", "CA", "BA", "V", "MN"],

        # ── 17. Fluorine-Fluorite ────────────────────────────────────────────────
        "Fluorine-Fluorite":  ["F", "BA", "SR", "PB", "ZN", "BE", "Y", "REE",
                            "U", "TH", "MN"],

        # ── 18. Vanadium ─────────────────────────────────────────────────────────
        "Vanadium":           ["V", "U", "MO", "SE", "AS", "P", "F", "TH",
                            "CR", "TI", "FE", "CO", "NI", "PB", "ZN"],

        # ── 19. Antimony ─────────────────────────────────────────────────────────
        "Antimony":           ["SB", "AS", "HG", "TL", "AU", "AG", "PB", "ZN",
                            "BI", "SE", "W", "F"],

        # ── 25. Tin ──────────────────────────────────────────────────────────────
        "Tin":                ["SN", "W", "MO", "BI", "AS", "F", "IN", "GA",
                            "GE", "BE", "NB", "TA", "AU", "AG"],

        # ── 21. Molybdenum ───────────────────────────────────────────────────────
        "Molybdenum":         ["MO", "CU", "W", "RE", "AU", "AG", "BI", "AS",
                            "SN", "F", "ZN", "PB", "CO"],

        # ── 22. Nickel ───────────────────────────────────────────────────────────
        "Nickel":             ["NI", "CO", "CU", "CR", "FE", "MN", "PGE", "PT",
                            "PD", "V", "TI", "AS"],

        # ── REE (full rare-earth element suite) ─────────────────────────────────
        "REE":                ["LA", "CE", "PR", "ND", "SM", "EU", "GD", "TB",
                            "DY", "HO", "ER", "TM", "YB", "LU", "Y",
                            "NB", "TA", "ZR", "HF", "SC", "TH", "U"],
        # --- Major elements (common rock-forming elements) ─────────────────────────────
        "Major": ["AL", "FE", "SI", "CA", "MG", "K", "NA"],
        }
        

        elem_col = self.element_col(gdf)
        if commidity not in COMMODITY_ELEMENTS.keys():
            self.logger.warning(f"Commodity '{commidity}' not recognized. No filtering applied.")
            return gdf

        elements = COMMODITY_ELEMENTS[commidity]
        removed_col = []

        if commidity == "Major":
            self.logger.info(f"Filtering for major elements: {elements}")
            for ele in elem_col:
                name = str(ele).strip().upper()
                name = name.replace('_PPM', '').strip()
                if name in elements:
                    self.logger.info(f"Removing element column: {name}")
                    gdf = gdf.drop(columns=[ele])
                    removed_col.append(name)
            self.report += ["", "-" * 100,
                            f"Major elements removed:", f"{removed_col}",
                            f"Total columns removed: {len(removed_col)} from {len(elem_col)} original columns."]
            return gdf
        
        else:
            self.logger.info(f"Filtering for commodity '{commidity}' elements: {elements}")
            for ele in elem_col:
                name = str(ele).strip().upper().replace('_PPM', '')
                if name not in elements:
                    self.logger.info(f"Removing element column: {name}")
                    gdf = gdf.drop(columns=[ele])
                    removed_col.append(name)
            self.report += ["", "-" * 100,
                            f"Filtered elements for commodity '{commidity}:", f"{removed_col}",
                            f"Total columns removed: {len(removed_col)} from {len(elem_col)} original columns."]
            return gdf

    def plot_data (self, gdf: gpd.GeoDataFrame, cmap: str = 'RdBu_r') -> None:
        
        from matplotlib.patches import Rectangle

        ppm_cols = self.element_col(gdf)
        if len(ppm_cols) < 3:
            return
        df = gdf[ppm_cols].copy()
        for col in ppm_cols:
            df[col] = np.log10(df[col].clip(lower=1e-6))
        df.columns = [c.replace('_PPM','') for c in ppm_cols]
        corr = df.corr()

        fig, ax = plt.subplots(figsize=(14, 12))
        mask = np.triu(np.ones_like(corr, dtype=bool))
        sns.heatmap(corr, mask=mask, annot=True, fmt='.2f', cmap=cmap,
                    center=0, vmin=-1, vmax=1,
                    linewidths=0.5, ax=ax, annot_kws={'size': 8})
        

        # Draw grid lines across the entire matrix
        n = len(corr.columns)

        for i in range(n + 1):
            if i == 0:
                continue
            else:
                ax.axhline(i, color='gray', linewidth=0.5)
                ax.axvline(i, color='gray', linewidth=0.5)

        ax.set_title(
            f"Element Correlation Matrix. \n"
            "Values are Pearson r on log₁₀-transformed concentrations.\n"
            "Strong positive correlation (red) may indicate co-genetic elements.",
            fontsize=12, fontweight='bold'
        )
        plt.tight_layout()
        plt.savefig(self.output_dir / "ngs_element_correlation.png", dpi=300)
        # plt.show()
        plt.close()
        self.logger.info("Saved: elements_correlation.png")

        """
        Log-scale box plots for all available elements, global + US-only variants.

        Outlier handling
        ----------------
        Outliers are SHOWN but their influence on axis scaling is suppressed by
        Winsorizing at the IQR outer fence (Q3 + 3×IQR) before plotting.  This
        preserves the visual signal of extreme values without letting a single
        extreme outlier collapse all other whiskers to invisibility.

        All concentrations are log₁₀-transformed.  Below-detection sentinels
        (≤ 0) are excluded before transformation.

        One page per 12 elements; pages are written as ngs_element_boxplots_<n>.png
        """
        

        page_size = 6
        n_pages = (len(ppm_cols) + page_size - 1) // page_size

        for page in range(n_pages):
            cols_page = ppm_cols[page * page_size: (page + 1) * page_size]
            n = len(cols_page)
            ncols = 3
            nrows = (n + ncols - 1) // ncols

            fig, axes = plt.subplots(
                nrows, ncols,
                figsize=(ncols * 4, nrows * 4),
                squeeze=False
            )
            # fig, axes = plt.subplots(
            #     nrows, ncols,
            #     figsize=(15, nrows * 5),
            #     squeeze=False
            # )

            for i, col in enumerate(cols_page):
                ax = axes[i // ncols][i % ncols]

                pos = gdf[col].dropna()
                pos = pos[pos > 0]

                if len(pos) < 5:
                    ax.set_visible(False)
                    continue

                # 1. Log10 transformation
                log_data = np.log10(pos)
                # log_data = pos


                # 2. Calculate outer IQR fence in log space
                q1 = float(log_data.quantile(0.25))
                q3 = float(log_data.quantile(0.75))
                iqr = q3 - q1

                upper_fence = q3 + 3.0 * iqr

                # 3. Cap extreme values in log space
                log_data_capped = log_data.clip(upper=upper_fence)

                # 4. Identify observations capped
                n_out = int((log_data > upper_fence).sum())


                # Common position and width
                box_center = 0.0
                box_width = 0.15

                # Vertical range
                y_min = float(log_data.min())
                y_max = float(log_data.max())
                y_range = max(y_max - y_min, 0.1)

                ylim = (
                    y_min - 0.05 * y_range,
                    y_max + 0.05 * y_range
                )

                # 1. Violin plot (right half only)
                vp = ax.violinplot(
                    log_data_capped.to_numpy(),
                    positions=[box_center],
                    widths=0.8,
                    showextrema=False,
                    showmedians=False
                )

                violin = vp['bodies'][0]

                # violin.set_facecolor('sandybrown')
                violin.set_facecolor('skyblue')
                violin.set_edgecolor('none')
                violin.set_alpha(0.4)
                violin.set_zorder(1)

                # Clip the left half of the violin
                from matplotlib.patches import Rectangle

                clip = Rectangle(
                    (box_center, ylim[0]),
                    1.0,
                    ylim[1] - ylim[0],
                    transform=ax.transData
                )

                violin.set_clip_path(clip)

                # 2. Scatter points (centered on boxplot)
                rng = np.random.default_rng(42 + page * 100 + i)

                x_jitter = rng.uniform(
                    box_center - box_width / 2,
                    box_center + box_width / 2,
                    size=len(log_data)
                )

                ax.scatter(
                    x_jitter,
                    log_data,
                    s=22,
                    color='steelblue',
                    alpha=0.65,
                    edgecolors='none',
                    zorder=2
                )

                # 3. Transparent boxplot (on top)
                ax.boxplot(
                    log_data_capped,
                    positions=[box_center],
                    widths=box_width,
                    whis=3.0,
                    patch_artist=True,
                    boxprops=dict(
                        facecolor='none',
                        edgecolor='black',
                        linewidth=1.0
                    ),
                    medianprops=dict(
                        color='red',
                        linewidth=1.0
                    ),
                    whiskerprops=dict(
                        color='black',
                        linewidth=1.0
                    ),
                    capprops=dict(
                        color='black',
                        linewidth=1.0
                    ),
                    showfliers=False,
                    zorder=3
                )

                # 4. Formatting
                ax.set_xlim(-0.2, 0.8)
                ax.set_ylim(ylim)

                ax.set_xticks([])
                ax.set_ylabel('log₁₀(ppm)', fontsize=9)
                ax.tick_params(axis='y', labelsize=8)
                ax.grid(axis='y', linestyle='--', alpha=0.3)
                ax.set_axisbelow(True)


                # 8. Formatting
                elem = col.replace('_PPM', '')

                title = f"{elem}  n={len(pos):,}"

                if n_out > 0:
                    title += f"\n({n_out} observations capped)"

                ax.set_title(
                    title,
                    fontsize=10,
                    fontweight='bold'
                )

                # ax.set_xlim(0.55, 1.45)
                # ax.set_ylim(ylim)

                # ax.set_xticks([])
                # ax.set_ylabel('log₁₀(ppm)', fontsize=9)

                # ax.tick_params(axis='y', labelsize=8)
                # ax.grid(axis='y', linestyle='--', alpha=0.3)

                # ax.set_axisbelow(True)

            # Hide unused subplot positions
            for j in range(n, nrows * ncols):
                axes[j // ncols][j % ncols].set_visible(False)

            fig.suptitle(
                f"Geochemical Element Distributions — Page {page+1}/{n_pages}\n"
                "Log₁₀ transformation; 3×IQR upper capping in log space",
                fontsize=13,
                fontweight='bold'
            )

            plt.tight_layout(rect=[0, 0, 1, 0.93])

            fname = f"eleLog_raincloud_p{page+1:02d}.png"

            plt.savefig(
                self.output_dir / fname,
                dpi=300,
                bbox_inches='tight'
            )

            # plt.show()
            plt.close()

        self.logger.info("Saved: element_raincloud_*.png")
        #         # 5. Plot distribution
        #         ax.boxplot(
        #             log_data_capped,
        #             whis=3.0,
        #             patch_artist=True,
        #             boxprops=dict(facecolor='steelblue', alpha=0.7),
        #             medianprops=dict(color='red', linewidth=2),
        #             whiskerprops=dict(linewidth=1.0),
        #             flierprops=dict(
        #                 marker='.',
        #                 markersize=2,
        #                 alpha=0.3,
        #                 color='orange'
        #             ),
        #             showfliers=True,
        #         )

        #         divider = make_axes_locatable(ax)
        #         ax_hist = divider.append_axes("right", size="30%", pad=0.05, sharey=ax)
        #         ax_hist.hist(log_data, bins=40, orientation='horizontal',
        #                     color='grey', alpha=0.7)
        #         ax_hist.tick_params(labelleft=False)
        #         ax_hist.set_xlabel("count", fontsize=6)

        #         elem = col.replace('_PPM', '')
        #         title = f"{elem}  n={len(pos):,}"

        #         if n_out > 0:
        #             title += f"\n({n_out} outliers capped at log-IQR×3)"

        #         ax.set_title(title, fontsize=9, fontweight='bold')
        #         ax.set_ylabel("log₁₀(ppm)", fontsize=7)
        #         ax.set_xticks([])
        #         ax.tick_params(axis='y', labelsize=7)
        #         ax.grid(axis='y', alpha=0.3)

        #     # Hide unused subplot positions
        #     for j in range(n, nrows * ncols):
        #         axes[j // ncols][j % ncols].set_visible(False)

        #     fig.suptitle(
        #         f"Element Concentration Distributions — page {page+1}/{n_pages}\n"
        #         "Log₁₀ transformation; 3×IQR upper capping in log space; "
        #         "box=IQR; red=median; remaining outliers shown.",
        #         fontsize=11,
        #         fontweight='bold'
        #     )

        #     plt.tight_layout()

        #     fname = f"element_boxplots_p{page+1:02d}_3.png"
        #     plt.savefig(self.output_dir / fname, dpi=300)
        #     plt.show()
        #     plt.close()

        # self.logger.info("Saved: element_boxplots_*.png")


    def interpolate_idw(
            self,
            gdf: gpd.GeoDataFrame,
            study_area: str,
            elements: list = None,
            grid_size: float = 50,
            power: float = 2,
            k: int = 12,
            transform: str = 'log10',
            max_distance: float = None
    ):
        """
        Perform IDW interpolation for multiple geochemical elements.

        Parameters
        ----------
        gdf : GeoDataFrame
            Original geochemical point dataset. Interpolation is performed
            using these points, not the study-area polygon.

        study_area : str
            Path to the study-area polygon shapefile. Used to define the
            interpolation extent and raster mask.

        output_dir : str
            Directory for output GeoTIFF files.

        elements : list, optional
            Elements to interpolate, e.g. ['AU', 'AS', 'CU'].
            If None, all elements detected by self.element_col(gdf) are used.

        grid_size : float
            Raster cell size in the units of the projected CRS.

        power : float
            IDW distance power.

        k : int
            Number of nearest sample points used for interpolation.

        transform : str
            Transformation applied to geochemical values:
            'none'          : original values
            'log10'         : log10 transformation
            'zscore'        : z-score standardization
            'log10_zscore'  : log10 followed by z-score standardization

        max_distance : float, optional
            Maximum distance from a raster cell to its nearest sample point.
            Cells beyond this distance are assigned NoData.
            If None, no maximum distance is applied.

        Returns
        -------
        dict
            Dictionary containing element names and their output raster paths.
        """

        interp_output_dir = self.output_dir.parent / "interpolated_rasters"
        os.makedirs(interp_output_dir, exist_ok=True)

        # 1. Identify and normalize element column names
        elem_col = self.element_col(gdf)

        # Preserve original column names for accessing the data
        element_map = {
            c.strip().upper().replace('_PPM', ''): c
            for c in elem_col
        }

        if elements is None:
            elements = list(element_map.keys())

        elements = [
            e.strip().upper().replace('_PPM', '')
            for e in elements
        ]

        missing = [e for e in elements if e not in element_map]

        if missing:
            raise ValueError(
                f"These elements were not found in the geochemical dataset: {missing}"
            )


        # 2. Read study area and establish the target CRS
        area_gdf = gpd.read_file(study_area)

        if area_gdf.empty:
            raise ValueError("The study-area shapefile is empty.")

        if area_gdf.crs is None:
            raise ValueError("The study-area shapefile has no CRS.")

        if gdf.crs is None:
            raise ValueError("The geochemical GeoDataFrame has no CRS.")

        # Reproject the original geochemical points to the study-area CRS
        points_gdf = gdf.to_crs(area_gdf.crs).copy()

        # Ensure the CRS uses projected linear units
        if not area_gdf.crs.is_projected:
            raise ValueError(
                "The study-area CRS must be projected. "
                "Use a projected CRS with suitable linear units for IDW."
            )

        # ---------------------------------------------------------
        # 3. Define raster extent and grid
        # ---------------------------------------------------------
        from shapely.geometry import Point

        # Combine study-area polygons
        minx, miny, maxx, maxy = area_gdf.total_bounds

        ncols = int(np.ceil((maxx - minx) / grid_size))
        nrows = int(np.ceil((maxy - miny) / grid_size))

        if ncols <= 0 or nrows <= 0:
            raise ValueError("Invalid raster dimensions. Check grid_size and study area.")

        study_geometry = area_gdf.geometry.union_all()

        # Create raster-cell centre coordinates
        x_coords = minx + (np.arange(ncols) + 0.5) * grid_size
        y_coords = maxy - (np.arange(nrows) + 0.5) * grid_size

        xx, yy = np.meshgrid(x_coords, y_coords)

        # Generate mask using vectorized Shapely operations
        from shapely import contains_xy

        study_mask = contains_xy(
            study_geometry,
            xx,
            yy
        )

        # minx, miny, maxx, maxy = area_gdf.total_bounds

        # ncols = int(np.ceil((maxx - minx) / grid_size))
        # nrows = int(np.ceil((maxy - miny) / grid_size))

        # if ncols <= 0 or nrows <= 0:
        #     raise ValueError("Invalid raster dimensions. Check grid_size and study area.")

        # # Upper-left corner and pixel size
        geotransform = (
            minx,
            grid_size,
            0,
            maxy,
            0,
            -grid_size
        )

        # # Cell-centre coordinates
        # x_coords = minx + (np.arange(ncols) + 0.5) * grid_size
        # y_coords = maxy - (np.arange(nrows) + 0.5) * grid_size

        # xx, yy = np.meshgrid(x_coords, y_coords)

        query_points = np.column_stack((xx.ravel(), yy.ravel()))

        # # ---------------------------------------------------------
        # # 4. Create study-area raster mask using GDAL
        # # ---------------------------------------------------------

        # mask_ds = gdal.GetDriverByName('MEM').Create(
        #     '',
        #     ncols,
        #     nrows,
        #     1,
        #     gdal.GDT_Byte
        # )

        # mask_ds.SetGeoTransform(geotransform)

        # spatial_ref = osr.SpatialReference()
        # spatial_ref.ImportFromWkt(area_gdf.crs.to_wkt())

        # mask_ds.SetProjection(spatial_ref.ExportToWkt())

        # mask_band = mask_ds.GetRasterBand(1)
        # mask_band.Fill(0)

        # # Create an OGR memory layer using the same CRS

        # memory_driver = ogr.GetDriverByName('Memory')
        # memory_ds = memory_driver.CreateDataSource('')

        # layer = memory_ds.CreateLayer(
        #     'study_area',
        #     srs=spatial_ref,
        #     geom_type=ogr.wkbUnknown
        # )

        # # Add all study-area geometries
        # for geom in area_gdf.geometry:
        #     if geom is None or geom.is_empty:
        #         continue

        #     feature = ogr.Feature(layer.GetLayerDefn())
        #     ogr_geom = ogr.CreateGeometryFromWkb(geom.wkb)

        #     feature.SetGeometry(ogr_geom)
        #     layer.CreateFeature(feature)

        #     feature = None

        # # Burn polygon areas into the mask
        # gdal.RasterizeLayer(
        #     mask_ds,
        #     [1],
        #     layer,
        #     burn_values=[1]
        # )

        # study_mask = mask_band.ReadAsArray().astype(bool)

        # memory_ds = None
        # mask_ds = None

        # ---------------------------------------------------------
        # 5. Interpolate each element
        # ---------------------------------------------------------

        output_paths = {}

        for element in elements:

            print(f"Interpolating {element}...")

            original_col = element_map[element]

            # Extract coordinates and original geochemical values
            coords = np.column_stack((
                points_gdf.geometry.x,
                points_gdf.geometry.y
            ))

            values = pd.to_numeric(
                points_gdf[original_col],
                errors='coerce'
            ).to_numpy(dtype=float)

            # Remove invalid geometries and missing/non-finite values
            valid = (
                np.isfinite(coords).all(axis=1) &
                np.isfinite(values)
            )

            coords = coords[valid]
            values = values[valid]

            if len(values) == 0:
                print(f"Skipping {element}: no valid sample values.")
                continue

            # -----------------------------------------------------
            # 6. Apply transformation
            # -----------------------------------------------------

            if transform in ('log10', 'log10_zscore'):

                # Log transformation requires positive values
                valid_positive = values > 0

                coords = coords[valid_positive]
                values = values[valid_positive]

                if len(values) == 0:
                    print(f"Skipping {element}: no positive values for log10.")
                    continue

                values = np.log10(values)

            elif transform not in ('none', 'zscore'):
                raise ValueError(
                    "transform must be 'none', 'log10', "
                    "'zscore', or 'log10_zscore'."
                )

            if transform in ('zscore', 'log10_zscore'):

                mean = np.mean(values)
                std = np.std(values)

                if std == 0:
                    print(f"Skipping {element}: standard deviation is zero.")
                    continue

                values = (values - mean) / std

            # -----------------------------------------------------
            # 7. Handle duplicate sample coordinates
            # -----------------------------------------------------

            # Average values at identical coordinates
            sample_df = pd.DataFrame({
                'x': coords[:, 0],
                'y': coords[:, 1],
                'value': values
            })

            sample_df = (
                sample_df
                .groupby(['x', 'y'], as_index=False)['value']
                .mean()
            )

            coords = sample_df[['x', 'y']].to_numpy()
            values = sample_df['value'].to_numpy()

            if len(values) == 0:
                continue

            # -----------------------------------------------------
            # 8. Build KDTree and perform IDW
            # -----------------------------------------------------

            tree = cKDTree(coords)

            actual_k = min(k, len(coords))

            distances, indices = tree.query(
                query_points,
                k=actual_k,
                distance_upper_bound=(
                    max_distance if max_distance is not None else np.inf
                )
            )

            # Ensure consistent dimensions when k = 1
            if actual_k == 1:
                distances = distances[:, np.newaxis]
                indices = indices[:, np.newaxis]

            # Valid neighbor indices
            valid_neighbors = (
                np.isfinite(distances) &
                (indices < len(values))
            )

            # Avoid invalid indices when indexing values
            safe_indices = np.where(
                valid_neighbors,
                indices,
                0
            )

            neighbor_values = values[safe_indices]

            # IDW weights
            weights = np.zeros_like(distances, dtype=float)

            nonzero = valid_neighbors & (distances > 0)

            weights[nonzero] = (
                1.0 / distances[nonzero] ** power
            )

            # Handle cells coinciding exactly with sample points
            exact = valid_neighbors & (distances == 0)
            has_exact = exact.any(axis=1)

            # For exact matches, use the sample value directly
            exact_rows = np.where(has_exact)[0]

            if len(exact_rows) > 0:
                first_exact = np.argmax(exact[exact_rows], axis=1)
                exact_indices = indices[exact_rows, first_exact]

            # Calculate weighted average
            weighted_sum = np.sum(
                weights * neighbor_values,
                axis=1
            )

            weight_sum = np.sum(weights, axis=1)

            interpolated = np.full(
                len(query_points),
                np.nan,
                dtype=float
            )

            valid_cells = weight_sum > 0

            interpolated[valid_cells] = (
                weighted_sum[valid_cells] / weight_sum[valid_cells]
            )

            if len(exact_rows) > 0:
                interpolated[exact_rows] = values[exact_indices]

            # -----------------------------------------------------
            # 9. Reshape and apply study-area mask
            # -----------------------------------------------------

            raster_array = interpolated.reshape(nrows, ncols)

            raster_array[~study_mask] = np.nan

            # -----------------------------------------------------
            # 10. Save GeoTIFF
            output_path = os.path.join(
                interp_output_dir,
                f'{element}_IDW_{grid_size}m.tif'
            )

            driver = gdal.GetDriverByName('GTiff')

            out_ds = driver.Create(
                output_path,
                ncols,
                nrows,
                1,
                gdal.GDT_Float32,
                options=['COMPRESS=LZW', 'TILED=YES']
            )

            if out_ds is None:
                raise RuntimeError(f"Could not create raster: {output_path}")

            out_ds.SetGeoTransform(geotransform)
            out_ds.SetProjection(area_gdf.crs.to_wkt())

            # Prepare output array
            nodata = -9999.0

            output_array = np.where(
                np.isfinite(raster_array),
                raster_array,
                nodata
            ).astype(np.float32)

            # Write using raw bytes instead of WriteArray()
            out_band = out_ds.GetRasterBand(1)

            out_band.SetNoDataValue(nodata)

            out_band.WriteRaster(
                0,
                0,
                ncols,
                nrows,
                output_array.tobytes(),
                buf_xsize=ncols,
                buf_ysize=nrows,
                buf_type=gdal.GDT_Float32
            )

            out_band.FlushCache()
            out_ds.FlushCache()

            out_ds = None

            output_paths[element] = output_path

            print(f"Saved: {output_path}")

        print(f"\nIDW interpolation completed: {len(output_paths)} raster(s).")

    def perform_clr_pca(
            self,
            gdf: gpd.GeoDataFrame,
            study_area: str,
            elements: list,
            n_components: int = None,
            grid_size: float = 50,
            power: float = 2,
            k: int = 12,
            max_distance: float = None
    ):
        """
        Perform CLR-transformed PCA on selected geochemical elements,
        generate raster maps for the first three PCs, and plot the
        element-PC correlation loading heatmap.

        Parameters
        ----------
        gdf : GeoDataFrame
            Original geochemical point dataset.

        study_area : str
            Study-area polygon shapefile.

        elements : list
            Selected elements, e.g. ['AU', 'AS', 'CU', 'PB', 'ZN'].

        n_components : int, optional
            Number of principal components to retain.
            If None, retain all possible components.

        grid_size : float
            Raster cell size in projected CRS units.

        power : float
            IDW distance power.

        k : int
            Number of nearest sample points used for IDW.

        max_distance : float, optional
            Maximum interpolation distance.

        Returns
        -------
        dict
            PCA results, scores, loadings, and output raster paths.
        """

        pca_output = self.output_dir.parent / "PCA"
        os.makedirs(pca_output, exist_ok=True)


        # 1. Identify and normalize element columns
        elem_col = self.element_col(gdf)

        element_map = {
            c.strip().upper().replace('_PPM', ''): c
            for c in elem_col
        }

        elements = [
            e.strip().upper().replace('_PPM', '')
            for e in elements
        ]

        missing = [e for e in elements if e not in element_map]

        if missing:
            raise ValueError(f"Elements not found: {missing}")

        if len(elements) < 2:
            raise ValueError("PCA requires at least two selected elements.")

        original_cols = [element_map[e] for e in elements]


        # 2. Prepare geochemical data
        points_gdf = gdf.copy()

        # Extract selected elements
        X = points_gdf[original_cols].apply(
            pd.to_numeric,
            errors='coerce'
        )

        # Remove rows containing missing values
        valid = X.notna().all(axis=1)

        points_gdf = points_gdf.loc[valid].copy()
        X = X.loc[valid].copy()

        # Remove invalid geometries
        valid_geometry = (
            points_gdf.geometry.notna() &
            ~points_gdf.geometry.is_empty &
            points_gdf.geometry.geom_type.eq('Point')
        )

        points_gdf = points_gdf.loc[valid_geometry].copy()
        X = X.loc[valid_geometry].copy()


        # 3. Replace non-positive values
        for col in original_cols:

            positive = X.loc[X[col] > 0, col]

            if positive.empty:
                raise ValueError(
                    f"{col} contains no positive values."
                )

            detection_value = positive.min() / 2

            X.loc[X[col] <= 0, col] = detection_value

        if (X <= 0).any().any():
            raise ValueError("CLR requires strictly positive values.")

        # ---------------------------------------------------------
        # 4. CLR transformation
        # ---------------------------------------------------------

        log_X = np.log(X.to_numpy(dtype=float))

        clr_matrix = (
            log_X -
            log_X.mean(axis=1, keepdims=True)
        )

        clr_df = pd.DataFrame(
            clr_matrix,
            columns=elements,
            index=X.index
        )

        print(f"CLR transformation completed: {len(clr_df)} samples.")


        # 5. Perform PCA
        max_components = min(clr_matrix.shape)

        if n_components is None:
            n_components = max_components

        if not 1 <= n_components <= max_components:
            raise ValueError(
                f"n_components must be between 1 and {max_components}."
            )

        pca = PCA(n_components=n_components)

        scores = pca.fit_transform(clr_matrix)

        pc_names = [
            f'PC{i + 1}'
            for i in range(n_components)
        ]

        scores_df = pd.DataFrame(
            scores,
            columns=pc_names,
            index=clr_df.index
        )

        explained = pca.explained_variance_ratio_ * 100


        # 6. Calculate element-PC correlation loadings
        # Correlation between each CLR-transformed element
        # and each principal component score.
        loadings = pca.components_.T

        loadings_df = pd.DataFrame(
            loadings,
            index=elements,
            columns=pc_names
        )


        # 7. Plot loading heatmap
        fig_width = max(7, n_components * 1.1)
        fig_height = max(5, len(elements) * 0.5)

        fig, ax = plt.subplots(
            figsize=(fig_width, fig_height)
        )

        sns.heatmap(
            loadings_df,
            annot=True,
            fmt='.2f',
            cmap='RdBu_r',
            center=0,
            vmin=-1,
            vmax=1,
            linewidths=0.5,
            # square=True,
            linecolor='white',
            cbar_kws={'label': 'Element-PC correlation'},
            ax=ax
        )

        ax.set_title(
            'PCA Element Loadings (CLR-transformed data)',
            fontsize=12,
            fontweight='bold'
        )

        ax.set_xlabel('Principal Components')
        ax.set_ylabel('Geochemical Elements')

        plt.tight_layout()

        plt.savefig(
            pca_output / 'PCA_loading_heatmap.png',
            dpi=300,
            bbox_inches='tight'
        )
        plt.show()
        plt.close()


        # 8. Prepare study-area raster grid
        area_gdf = gpd.read_file(study_area)

        if area_gdf.empty or area_gdf.crs is None:
            raise ValueError("Invalid study-area shapefile or missing CRS.")

        if points_gdf.crs is None:
            raise ValueError("Geochemical dataset has no CRS.")

        if not area_gdf.crs.is_projected:
            raise ValueError("Study-area CRS must be projected.")

        points_gdf = points_gdf.to_crs(area_gdf.crs)

        minx, miny, maxx, maxy = area_gdf.total_bounds

        ncols = int(np.ceil((maxx - minx) / grid_size))
        nrows = int(np.ceil((maxy - miny) / grid_size))

        if ncols <= 0 or nrows <= 0:
            raise ValueError("Invalid raster dimensions.")

        geotransform = (
            minx,
            grid_size,
            0,
            maxy,
            0,
            -grid_size
        )

        x_coords = minx + (np.arange(ncols) + 0.5) * grid_size
        y_coords = maxy - (np.arange(nrows) + 0.5) * grid_size

        xx, yy = np.meshgrid(x_coords, y_coords)

        query_points = np.column_stack((
            xx.ravel(),
            yy.ravel()
        ))

        # Shapely study-area mask
        study_geometry = area_gdf.geometry.union_all()

        study_mask = contains_xy(
            study_geometry,
            xx,
            yy
        )

        # 9. Interpolate the first three PC scores using IDW
        n_maps = min(3, n_components)

        coords = np.column_stack((
            points_gdf.geometry.x,
            points_gdf.geometry.y
        ))

        # Use the same sample rows that were used for PCA
        score_values = scores_df.to_numpy()

        output_paths = {}

        for j in range(n_maps):

            pc = f'PC{j + 1}'

            print(f"Interpolating {pc}...")

            values = score_values[:, j]

            # Handle duplicate coordinates
            sample_df = pd.DataFrame({
                'x': coords[:, 0],
                'y': coords[:, 1],
                'value': values
            })

            sample_df = (
                sample_df
                .groupby(['x', 'y'], as_index=False)['value']
                .mean()
            )

            sample_coords = sample_df[['x', 'y']].to_numpy()
            sample_values = sample_df['value'].to_numpy()

            tree = cKDTree(sample_coords)

            actual_k = min(k, len(sample_coords))

            distances, indices = tree.query(
                query_points,
                k=actual_k,
                distance_upper_bound=(
                    max_distance if max_distance is not None else np.inf
                )
            )

            if actual_k == 1:
                distances = distances[:, None]
                indices = indices[:, None]

            valid_neighbors = (
                np.isfinite(distances) &
                (indices < len(sample_values))
            )

            safe_indices = np.where(
                valid_neighbors,
                indices,
                0
            )

            neighbor_values = sample_values[safe_indices]

            weights = np.zeros_like(distances, dtype=float)

            nonzero = valid_neighbors & (distances > 0)

            weights[nonzero] = (
                1.0 / distances[nonzero] ** power
            )

            # Exact sample-coordinate matches
            exact = valid_neighbors & (distances == 0)

            has_exact = exact.any(axis=1)
            exact_rows = np.where(has_exact)[0]

            weighted_sum = np.sum(
                weights * neighbor_values,
                axis=1
            )

            weight_sum = np.sum(weights, axis=1)

            interpolated = np.full(
                len(query_points),
                np.nan,
                dtype=float
            )

            valid_cells = weight_sum > 0

            interpolated[valid_cells] = (
                weighted_sum[valid_cells] /
                weight_sum[valid_cells]
            )

            if len(exact_rows) > 0:

                first_exact = np.argmax(
                    exact[exact_rows],
                    axis=1
                )

                exact_indices = indices[
                    exact_rows,
                    first_exact
                ]

                interpolated[exact_rows] = sample_values[exact_indices]

            # Reshape and apply polygon mask
            raster_array = interpolated.reshape(nrows, ncols)

            raster_array[~study_mask] = np.nan


            # 10. Write PC raster using GDAL
            output_path = pca_output / f'{pc}_IDW_{grid_size}m.tif'

            driver = gdal.GetDriverByName('GTiff')

            out_ds = driver.Create(
                str(output_path),
                ncols,
                nrows,
                1,
                gdal.GDT_Float32,
                options=['COMPRESS=LZW', 'TILED=YES']
            )

            if out_ds is None:
                raise RuntimeError(f"Could not create {output_path}")

            out_ds.SetGeoTransform(geotransform)
            out_ds.SetProjection(area_gdf.crs.to_wkt())

            nodata = -9999.0

            output_array = np.where(
                np.isfinite(raster_array),
                raster_array,
                nodata
            ).astype(np.float32)

            out_band = out_ds.GetRasterBand(1)

            out_band.SetNoDataValue(nodata)

            # WriteRaster avoids the GDAL/NumPy gdal_array compatibility issue
            out_band.WriteRaster(
                0,
                0,
                ncols,
                nrows,
                output_array.tobytes(),
                buf_xsize=ncols,
                buf_ysize=nrows,
                buf_type=gdal.GDT_Float32
            )

            out_band.FlushCache()
            out_ds.FlushCache()

            out_ds = None

            output_paths[pc] = str(output_path)

            print(
                f"Saved {pc}: {output_path} "
                f"({explained[j]:.2f}% variance)"
            )

        # 11. Return PCA results
        results = {
            'pca': pca,
            'clr_data': clr_df,
            'scores': scores_df,
            'loadings': loadings_df,
            'explained': explained,
            'elements': elements,
            'n_components': n_components,
            'n_samples': len(clr_df),
            'raster_paths': output_paths
        }

        print("\nCLR-PCA completed.")
        print(f"Samples: {len(clr_df)}")
        print(f"Elements: {len(elements)}")
        print(f"Components retained: {n_components}")
        print(f"Variance explained: {explained.sum():.2f}%")

        return results


    def plot_pca_loadings(self, result: dict, pcs: int = None) -> None:
        """
        Plot individual horizontal loading charts for selected PCs.

        Parameters
        ----------
        result : dict
            PCA result containing 'loadings' and 'explained'.
        pcs : int, optional
            Number of PCs to plot, starting from PC1.
            If None, plots all available PCs.
        """

        pca_output = self.output_dir.parent / "PCA"
        os.makedirs(pca_output, exist_ok=True)

        loadings = result['loadings']
        explained = result['explained']

        # Determine the number of PCs to plot
        n_pcs = len(loadings.columns) if pcs is None else min(pcs, len(loadings.columns))

        for pc_idx in range(n_pcs):

            pc = loadings.columns[pc_idx]

            vals = loadings[pc].sort_values()

            colors = [
                '#e74c3c' if v > 0 else '#3498db'
                for v in vals
            ]

            fig, ax = plt.subplots(
                figsize=(7, max(5, len(vals) * 0.45))
            )

            ax.barh(
                vals.index.tolist(),
                vals.tolist(),
                color=colors,
                edgecolor='white',
                linewidth=0.5
            )

            ax.axvline(
                0,
                color='black',
                linewidth=1
            )

            ax.set_xlabel('Loading Score', fontsize=10)

            ax.set_title(
                f'{pc} Loadings ({explained[pc_idx]:.2f}% variance)',
                fontsize=11,
                fontweight='bold'
            )

            ax.tick_params(labelsize=9)

            ax.grid(
                axis='x',
                alpha=0.3
            )

            # Use symmetric limits around zero
            max_abs = max(abs(vals.min()), abs(vals.max()))
            ax.set_xlim(-max_abs * 1.1, max_abs * 1.1)

            plt.tight_layout()

            plt.savefig(
                pca_output / f'{pc}_loadings.png',
                dpi=300,
                bbox_inches='tight'
            )

            plt.show()
            plt.close()

    def _nearest_join(
            self,
            gchs: gpd.GeoDataFrame,
            comms: gpd.GeoDataFrame,
            max_km: float,
        ) -> gpd.GeoDataFrame:
            from scipy.spatial import cKDTree

            comms = gpd.read_file(comms) if isinstance(comms, (str, Path)) else comms.copy()
    

            dep_comm_col = _col(comms, 'commod1',  'COMMOD1',  'primary_commodity')
            dep_found = comms[dep_comm_col].dropna().unique() if dep_comm_col else []


            self.logger.info(
                f"cKDTree nearest: {len(gchs):,} samples "
                f"x {len(comms):,} deposits  max={max_km}km…"
            )
    
            sam_xy = gdf_to_xy(gchs)
            dep_xy = gdf_to_xy(comms)
    
            tree = cKDTree(dep_xy)
            dist_m, idx = tree.query(sam_xy, k=1, distance_upper_bound=max_km * 1000,
                                     workers=-1)
    
            no_match = np.isinf(dist_m)
            idx_safe = np.where(no_match, 0, idx)   # temp index for attribute lookup
    
            # result = pd.DataFrame(index=gchs.index)
            gchs['nearest_deposit_dist_km']   = np.where(no_match, np.nan, dist_m / 1000)
            gchs['nearest_deposit_commodity'] = np.where(no_match, np.nan,
                                                            comms[dep_comm_col].iloc[idx_safe].values
                                                            if dep_comm_col else np.nan)
            
            for comm in dep_found:
                    gchs[f'dist_to_{comm.lower()}_km'] = np.where(
                        gchs['nearest_deposit_commodity'] == comm,
                        gchs['nearest_deposit_dist_km'],
                        np.nan
                    )
            print(f"Nearest deposit join completed: {len(gchs):,} samples.")
            print(f"Samples with no nearby deposit within {max_km} km: {no_match.sum():,}")
            print(gchs.head())
            return gchs

    def _enrichment_analysis(self, gdf: gpd.GeoDataFrame) -> Optional[gpd.GeoDataFrame]:
        """
        Compute enrichment/depletion of each element near vs far (background).

        Signal zone  : samples within <1 km of a deposit of the TARGET commodity.
        Background   : samples > _BACKGROUND_KM (7 km) from their nearest known
                       deposit.  Samples within _BG_EXCLUSION_KM (2 km) of ANY
                       other deposit are additionally excluded to avoid background
                       contamination from nearby mineralisation of a different type.
        The robust background estimator (IQR outer-fence winsorization) handles
        residual outliers.

        Returns a DataFrame with columns:
          commodity, element, near_median_ppm, background_median_ppm,
          enrichment_ratio, log2_ratio, n_near, n_background
        """
        dist_col = 'nearest_deposit_dist_km'
        comm_col = 'nearest_deposit_commodity'
        COMMODITY_ELEMENTS = ["Gold", "Copper", "Zinc", "Lead", "Silver", "Molybdenum"]
        elements = self._elem


        # Global background: samples > _BACKGROUND_KM from their nearest deposit,
        # and additionally > _BG_EXCLUSION_KM from ANY deposit (handled by the
        # nearest-deposit distance proxy — if the nearest deposit is >_BACKGROUND_KM
        # away, all other deposits are at least as far).
        if dist_col in gdf.columns:
            bg_global = gdf[gdf[dist_col].isna() | (gdf[dist_col] > _BACKGROUND_KM)]
        else:
            bg_global = gdf[~gdf['near_deposit']] if 'near_deposit' in gdf.columns else gdf

        if len(bg_global) < _MIN_BG_SAMPLES:
            bg_global = gdf  # last-resort fallback

        self.logger.info(
            f"Global background: {len(bg_global):,} samples "
            f"(>{_BACKGROUND_KM:.0f} km from nearest deposit of any commodity)"
        )

        rows = []
        for comm in COMMODITY_ELEMENTS:
            # Per-commodity signal: < 1 km from a deposit of THIS commodity
            comm_dist_col = f"dist_to_{comm.lower().replace(' ', '_').replace('-', '_')}_km"
            if comm_dist_col in gdf.columns:
                near = gdf[gdf[comm_dist_col].notna() & (gdf[comm_dist_col] < 1.0)]
            elif dist_col in gdf.columns and comm_col in gdf.columns:
                near = gdf[
                    gdf[dist_col].notna() &
                    (gdf[dist_col] < 1.0) &
                    gdf[comm_col].fillna('').str.lower().str.contains(
                        comm.lower(), regex=False
                    )
                ]
            elif dist_col in gdf.columns:
                near = gdf[gdf[dist_col].notna() & (gdf[dist_col] < 1.0)]
            else:
                near = gdf[gdf['near_deposit']] if 'near_deposit' in gdf.columns else gdf.head(0)

            if len(near) < 5:
                self.logger.debug(f"  {comm}: only {len(near)} signal samples, skipping")
                continue

            self.logger.debug(
                f"  {comm}: {len(near):,} signal samples (<1 km, "
                f"nearest_commodity contains '{comm}')"
            )

            for col in elements:
                if col is None:
                    continue
                nd = _mask_sentinel(near[col]).dropna()
                if len(nd) < 5:
                    continue
                # Robust background median (IQR-winsorized, with global fallback)
                bm, n_clip = _robust_background_median(
                    bg_global[col], gdf[col], return_outlier_count=True
                )
                if bm is None:
                    continue
                nm = float(nd.median())
                ratio      = nm / bm if bm > 0 else np.nan
                log2_ratio = (
                    np.log2(ratio)
                    if (ratio is not None and not np.isnan(ratio) and ratio > 0)
                    else np.nan
                )
                n_bg = int(_mask_sentinel(bg_global[col]).dropna().__len__())
                rows.append({
                    'commodity':             comm,
                    'element':               col,
                    'near_median_ppm':       nm,
                    'background_median_ppm': bm,
                    'enrichment_ratio':      ratio,
                    'log2_ratio':            log2_ratio,
                    'n_near':                len(nd),
                    'n_background':          n_bg,
                    'n_outliers_clipped':    n_clip,
                })

        if not rows:
            return None

        output = self.output_dir.parent / "Correlation"
        os.makedirs(output, exist_ok=True)
        df = pd.DataFrame(rows)
        df.to_csv(output / "gch_comm_enrichment.csv", index=False)
        self.logger.info("Enrichment CSV saved.")
        return df

    def _plot_enrichment_per_commodity(self, enrichment: Optional[pd.DataFrame]) -> None:
        """
        Lollipop / diverging-stem chart of log2(enrichment ratio) per commodity.

        Elements are sorted by log2 ratio.  Positive = enriched near deposit,
        negative = depleted (potential depletion halo or anti-correlated pathfinder).
        Up to 20 elements shown per commodity.
        """
        if enrichment is None or enrichment.empty:
            return

        output_dir = self.output_dir.parent / "Correlation"

        # Note: this function receives a pre-computed enrichment DataFrame so it
        # cannot call _qualified_elements directly (no gdf available).  The
        # enrichment DataFrame was already built from the same ≥5-sample gate
        # in _enrichment_analysis, so its rows already satisfy the data-
        # availability requirement on both sides.  No further filtering needed
        # here beyond the existing dropna(log2_ratio) guard.
        for comm, sub in enrichment.groupby('commodity'):
            sub = sub.dropna(subset=['log2_ratio']).copy()
            sub = sub.sort_values('log2_ratio', ascending=True)
            if sub.empty:
                continue

            # Keep at most 20 elements; prefer the most extreme values on each side
            if len(sub) > 20:
                n_pos = min(10, (sub['log2_ratio'] > 0).sum())
                n_neg = min(10, (sub['log2_ratio'] <= 0).sum())
                sub = pd.concat([
                    sub[sub['log2_ratio'] <= 0].tail(n_neg),
                    sub[sub['log2_ratio'] >  0].head(n_pos),
                ])
                sub = sub.sort_values('log2_ratio', ascending=True)

            fig, ax = plt.subplots(figsize=(10, max(5, len(sub) * 0.55)))

            # Diverging colours: red = enriched, blue = depleted
            colors = ['#e74c3c' if v > 0 else '#3498db' for v in sub['log2_ratio']]

            # Stem lines
            y_pos = np.arange(len(sub))
            ax.hlines(y_pos, 0, sub['log2_ratio'].tolist(),
                      colors=colors, linewidth=2.0, alpha=0.8)
            # Dots (lollipop heads)
            ax.scatter(sub['log2_ratio'].tolist(), y_pos.tolist(),
                       color=colors, s=90, zorder=5, edgecolors='white', linewidth=0.8)

            # Reference lines
            ax.axvline(0,    color='black', lw=1.5, zorder=3)
            ax.axvline( 1,   color='#e74c3c', linestyle=':', lw=1.0, alpha=0.7)
            ax.axvline(-1,   color='#3498db', linestyle=':', lw=1.0, alpha=0.7)

            ax.set_yticks(y_pos.tolist())
            ax.set_yticklabels(sub['element'].tolist(), fontsize=10)
            ax.set_xlabel(
                "log₂(enrichment ratio)  [near-deposit median / background median]\n"
                ">0 = enriched near deposit   <0 = depleted",
                fontsize=10
            )
            ax.set_title(
                f"Geochemical Enrichment / Depletion near {comm} Deposits\n"
                f"Signal zone = <1 km  |  "
                f"background = samples > {_BACKGROUND_KM:.0f} km from any deposit\n"
                f"n_near = {int(sub['n_near'].iloc[0]):,}   n_background = {int(sub['n_background'].iloc[0]):,}\n"
                "Dashed lines = ±1 log₂ unit (2× enrichment / depletion)",
                fontsize=10, fontweight='bold'
            )

            # Annotate ratio values
            for yi, (_, row) in zip(y_pos.tolist(), sub.iterrows()):
                val = row['log2_ratio']
                ha  = 'left' if val >= 0 else 'right'
                offset = 0.07 if val >= 0 else -0.07
                ax.text(val + offset, yi, f"×{row['enrichment_ratio']:.2f}",
                        va='center', ha=ha, fontsize=8)

            ax.grid(axis='x', alpha=0.3)
            ax.set_axisbelow(True)
            plt.tight_layout()
            fname = "enrichment_" + comm.replace(' ', '_').replace('/', '_') + ".png"
            plt.savefig(output_dir / fname, dpi=300)
            plt.show()
            plt.close()
        self.logger.info("Saved: enrichment_*.png")
        

    def generate_report(self, gdf: gpd.GeoDataFrame) -> str:
        """Generate a processing report."""
        lines = []
        sep = "=" * 100
        lines += [sep,
                  " (...Region...) — GEOCHEMICAL SURVEY  |  ANALYSIS REPORT",
                  "Data represent composite bulk geochemical analyses of soil and stream-sediment.",
                  sep,
                  "Author: Abdallah M. Mohamed Taha",
                  f"Generated  : {datetime.now():%Y-%m-%d %H:%M:%S}",
                  "-" * 100,
                  f"Total records : {self.data_length:,}",
                  f"Element columns : {self.col_num}"]
        b = gdf.total_bounds
        crs_ = gdf.crs.to_string() if gdf.crs else "Unknown"
        lines += [f"GEOGRAPHIC BOUNDS (WGS84): W: {b[0]:.4f}  S: {b[1]:.4f}  E: {b[2]:.4f}  N: {b[3]:.4f}",
                  f'crs:{crs_}']
        lines += self.report
        
        lines += ["", sep, "END OF GEOCHEMICAL PROCESSING REPORT", sep]
        text = "\n".join(lines)
        path = self.output_dir / f"Geoch_proc_report_{datetime.now():%Y%m%d_%H%M%S}.txt"
        path.write_text(text)
        self.logger.info(f"Geochmical processing report: {path}")

        




    # Additional methods for visualization, clipping, text processing,
    # data type conversion, missing value handling, normalization,
    # statistical analysis, and feature mapping would be implemented here

def main():
    # Example usage of the GeoChimProcessor class
    data_dir = Path("E:/PhD/Data/Block_23")
    output_dir = Path("E:/PhD/Data/Block_23/check_geoch")
    study_area_shapefile = "E:/PhD/Data/Block_23/StudyArea.shp"
    commedity_dir = "E:/PhD/Data/Block_23/commodity.shp"
    processor = GeoChimProcessor(data_dir, output_dir)

    # Load data
    df = processor.load_data_csv("Block23 Stream sediment.csv")

    # Check and convert coordinates
    df = processor.check_and_convert_coordinates(df)

    # Convert to shapefile
    gdf = processor.csv_to_geodataframe(df, output_dir / "geochemical_data.gpkg", crs_= '32636')


    # Check and convert element units
    gdf = processor.check_elements_units(gdf)
    # print(gdf.head())
    # print(gdf.columns)
    gdf_clipped = processor.keep_data_within_study_area(gdf, study_area_shapefile, save=True)
    gdf_cleaned = processor.remove_duplicates(gdf_clipped)
    gdf_cleaned = processor.keep_withPercentage(gdf_cleaned, perc=0.4)
    gdf_au = processor.filter_elements_of_interest(gdf_cleaned, commidity="Major")
    processor.check_data_quality(gdf_au)
    processor.generate_report(gdf_au)
    processor.plot_data(gdf_au)
    processor.interpolate_idw(
        gdf_au,
        study_area=study_area_shapefile,
        elements=["ZN", "V", "TI", "TE", "TA", "SE", "SB", "PB", "GE", "BI", "AS"],  # Interpolate all elements
        grid_size=50,
        power=2,
        k=12,
        transform='zscore',
        max_distance=None
    )
    pca_results = processor.perform_clr_pca(
        gdf_au,
        study_area=study_area_shapefile,
        elements=["AU", "W", "ZN", "V", "TI", "TE", "TA", "SE", "SB", "PB", "GE", "BI", "AS"],
        n_components=3,
        grid_size=50,
        power=2,
        k=12,
        max_distance=None
    )
    processor.plot_pca_loadings(pca_results)
    gdf_nearest = processor._nearest_join(gdf_au, commedity_dir, max_km=50)
    enrichment = processor._enrichment_analysis(gdf_nearest)
    processor._plot_enrichment_per_commodity(enrichment)

if __name__ == "__main__":
    main()