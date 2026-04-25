"""
src/geo/geo_intelligence.py
Geo-spatial intelligence:
  - DBSCAN clustering to find accident-prone zones
  - Risk score lookup for any lat/lon point
  - Heatmap data generation for Folium
"""

import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import numpy as np
import pandas as pd
import joblib
from typing import List, Dict, Tuple, Optional
from sklearn.cluster import DBSCAN
from sklearn.preprocessing import StandardScaler

from config.settings import (
    ACCIDENTS_CSV, GEO_CLUSTERS, DBSCAN_EPS,
    DBSCAN_MIN_SAMPLES, HIGH_RISK_CLUSTER_THRESHOLD
)


class GeoIntelligence:
    """
    Builds and serves geo-spatial accident risk intelligence.
    
    Usage:
        geo = GeoIntelligence()
        geo.fit()                          # or geo.load() if already trained
        score = geo.get_risk_score(lat, lon)
        heatmap_data = geo.get_heatmap_data()
    """

    def __init__(self):
        self.clusters_df:   Optional[pd.DataFrame] = None
        self.cluster_risks: Optional[Dict[int, float]] = None
        self.scaler:        Optional[StandardScaler] = None
        self._fitted        = False

    # ── Build clusters from accident data ─────────────────────────────────────
    def fit(self, csv_path=ACCIDENTS_CSV) -> "GeoIntelligence":
        df = pd.read_csv(csv_path)

        # Normalise severity column
        if "accident_severity" in df.columns and "risk_level" not in df.columns:
            df.rename(columns={"accident_severity": "risk_level"}, inplace=True)

        df = df.dropna(subset=["latitude", "longitude", "risk_level"])
        df["risk_level"] = df["risk_level"].str.lower().str.strip()

        coords = df[["latitude", "longitude"]].values

        # DBSCAN — eps in degrees (~5.5 km), min_samples controls cluster density
        db = DBSCAN(eps=DBSCAN_EPS, min_samples=DBSCAN_MIN_SAMPLES, metric="haversine",
                    algorithm="ball_tree", n_jobs=-1)
        # haversine needs radians
        coords_rad = np.radians(coords)
        labels     = db.fit_predict(coords_rad)

        df["cluster"] = labels

        # Compute risk fraction per cluster
        cluster_risks: Dict[int, float] = {}
        for cid in np.unique(labels):
            if cid == -1:   # noise points
                continue
            subset     = df[df["cluster"] == cid]
            high_frac  = (subset["risk_level"] == "high").mean()
            med_frac   = (subset["risk_level"] == "medium").mean()
            # Weighted risk score: high=1.0, medium=0.5, low=0.0
            risk_score = float(high_frac * 1.0 + med_frac * 0.5)
            cluster_risks[cid] = round(risk_score, 4)

        self.clusters_df   = df
        self.cluster_risks = cluster_risks
        self._fitted       = True

        n_clusters = len(cluster_risks)
        high_risk  = sum(1 for v in cluster_risks.values() if v >= HIGH_RISK_CLUSTER_THRESHOLD)
        print(f"[Geo] DBSCAN found {n_clusters} clusters | {high_risk} high-risk zones")

        # Save
        joblib.dump(
            {"clusters_df": df, "cluster_risks": cluster_risks},
            GEO_CLUSTERS, compress=3
        )
        return self

    def load(self) -> "GeoIntelligence":
        if not os.path.exists(GEO_CLUSTERS):
            print("[Geo] No saved clusters — fitting from data …")
            return self.fit()
        data = joblib.load(GEO_CLUSTERS)
        self.clusters_df   = data["clusters_df"]
        self.cluster_risks = data["cluster_risks"]
        self._fitted       = True
        return self

    # ── Point lookup ──────────────────────────────────────────────────────────
    def get_risk_score(self, lat: float, lon: float, radius_deg: float = 0.08) -> float:
        """
        Return geo-spatial risk score [0.0–1.0] for a lat/lon point.
        Finds nearby historical accidents and computes weighted risk.
        Returns 0.5 (neutral) if no nearby data.
        """
        if not self._fitted or self.clusters_df is None:
            return 0.5

        df = self.clusters_df
        # Bounding box fast filter
        nearby = df[
            (df["latitude"].between(lat - radius_deg, lat + radius_deg)) &
            (df["longitude"].between(lon - radius_deg, lon + radius_deg))
        ]

        if len(nearby) == 0:
            return 0.5

        weights = {"high": 1.0, "medium": 0.5, "low": 0.0}
        risk_values = nearby["risk_level"].map(weights).fillna(0.5)

        # Distance-weighted average
        dists = np.sqrt((nearby["latitude"] - lat)**2 + (nearby["longitude"] - lon)**2)
        dists = dists.replace(0, 1e-6)
        inv_dist_weights = 1.0 / dists
        score = float(np.average(risk_values, weights=inv_dist_weights))
        return round(np.clip(score, 0.0, 1.0), 4)

    # ── Heatmap data for Folium ───────────────────────────────────────────────
    def get_heatmap_data(
        self,
        severity_filter: Optional[str] = None
    ) -> List[List[float]]:
        """
        Returns [[lat, lon, weight], ...] for folium.HeatMap.
        severity_filter: 'high' | 'medium' | 'low' | None (all)
        """
        if not self._fitted or self.clusters_df is None:
            return []

        df = self.clusters_df.copy()
        if severity_filter:
            df = df[df["risk_level"] == severity_filter.lower()]

        weight_map = {"high": 1.0, "medium": 0.5, "low": 0.2}
        df["weight"] = df["risk_level"].map(weight_map).fillna(0.3)

        return df[["latitude", "longitude", "weight"]].values.tolist()

    # ── High-risk cluster centroids for map markers ───────────────────────────
    def get_high_risk_zones(self) -> List[Dict]:
        """
        Returns list of high-risk cluster info dicts for map display.
        """
        if not self._fitted or self.clusters_df is None:
            return []

        zones = []
        for cid, risk_score in self.cluster_risks.items():
            if risk_score < HIGH_RISK_CLUSTER_THRESHOLD:
                continue
            subset  = self.clusters_df[self.clusters_df["cluster"] == cid]
            centroid_lat = float(subset["latitude"].mean())
            centroid_lon = float(subset["longitude"].mean())
            city = subset["city"].mode()[0] if "city" in subset.columns else "Unknown"
            zones.append({
                "cluster_id":    cid,
                "centroid_lat":  round(centroid_lat, 5),
                "centroid_lon":  round(centroid_lon, 5),
                "risk_score":    risk_score,
                "accident_count": len(subset),
                "high_pct":      round((subset["risk_level"] == "high").mean() * 100, 1),
                "city":          city,
            })

        return sorted(zones, key=lambda z: z["risk_score"], reverse=True)


# ─── Singleton ────────────────────────────────────────────────────────────────
geo_intel = GeoIntelligence()


if __name__ == "__main__":
    geo_intel.fit()
    score = geo_intel.get_risk_score(12.97, 77.59)
    print(f"Risk score for Bangalore centre: {score:.3f}")
    zones = geo_intel.get_high_risk_zones()
    print(f"High-risk zones found: {len(zones)}")
    for z in zones[:3]:
        print(f"  Cluster {z['cluster_id']} | {z['city']} | risk={z['risk_score']:.2f} | {z['accident_count']} accidents")