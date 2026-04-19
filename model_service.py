from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


class RiceYieldPredictor:
    """Scenario-oriented rice yield predictor built directly from the uploaded CSV."""

    target_col = "RICE YIELD (Kg per ha)"
    feature_specs = {
        "Rain_June": {
            "label": "Mua thang 6",
            "description": "Luong mua dau vu kharif.",
            "group": "Khi hau",
            "unit": "mm",
            "step": 5.0,
        },
        "Rain_July": {
            "label": "Mua thang 7",
            "description": "Luong mua giua vu.",
            "group": "Khi hau",
            "unit": "mm",
            "step": 5.0,
        },
        "Rain_Aug": {
            "label": "Mua thang 8",
            "description": "Luong mua giua cuoi vu.",
            "group": "Khi hau",
            "unit": "mm",
            "step": 5.0,
        },
        "Rain_Sept": {
            "label": "Mua thang 9",
            "description": "Luong mua cuoi vu.",
            "group": "Khi hau",
            "unit": "mm",
            "step": 5.0,
        },
        "Tavg_June": {
            "label": "Nhiet do TB thang 6",
            "description": "Nhiet do trung binh dau vu.",
            "group": "Nhiet do",
            "unit": "degC",
            "step": 0.1,
        },
        "Tavg_July": {
            "label": "Nhiet do TB thang 7",
            "description": "Nhiet do trung binh giua vu.",
            "group": "Nhiet do",
            "unit": "degC",
            "step": 0.1,
        },
        "Tavg_Aug": {
            "label": "Nhiet do TB thang 8",
            "description": "Nhiet do trung binh giua cuoi vu.",
            "group": "Nhiet do",
            "unit": "degC",
            "step": 0.1,
        },
        "Tavg_Sept": {
            "label": "Nhiet do TB thang 9",
            "description": "Nhiet do trung binh cuoi vu.",
            "group": "Nhiet do",
            "unit": "degC",
            "step": 0.1,
        },
        "GDD": {
            "label": "GDD",
            "description": "Tong nhiet huu hieu cho cay lua.",
            "group": "Nhiet do",
            "unit": "GDD",
            "step": 0.5,
        },
        "Kharif_Tdiff_Mean": {
            "label": "Bien do nhiet vu kharif",
            "description": "Do lech nhiet trung binh trong vu.",
            "group": "Nhiet do",
            "unit": "degC",
            "step": 0.1,
        },
        "Runoff_June": {
            "label": "Runoff thang 6",
            "description": "Dong chay mat dau vu.",
            "group": "Thuy van",
            "unit": "chi so",
            "step": 5.0,
        },
        "Runoff_July": {
            "label": "Runoff thang 7",
            "description": "Dong chay mat giua vu.",
            "group": "Thuy van",
            "unit": "chi so",
            "step": 5.0,
        },
        "Runoff_Aug": {
            "label": "Runoff thang 8",
            "description": "Dong chay mat giua cuoi vu.",
            "group": "Thuy van",
            "unit": "chi so",
            "step": 5.0,
        },
        "Runoff_Sept": {
            "label": "Runoff thang 9",
            "description": "Dong chay mat cuoi vu.",
            "group": "Thuy van",
            "unit": "chi so",
            "step": 5.0,
        },
        "Wind_Speed_Kharif": {
            "label": "Toc do gio mua vu",
            "description": "Gio trung binh trong vu.",
            "group": "Canh tac",
            "unit": "m/s",
            "step": 0.1,
        },
        "Water_Deficit_Kharif": {
            "label": "Thieu hut nuoc mua vu",
            "description": "Muc thieu nuoc tong hop trong vu.",
            "group": "Thuy van",
            "unit": "chi so",
            "step": 1.0,
        },
        "RICE_IRRIGATED_RATIO": {
            "label": "Ty le lua duoc tuoi",
            "description": "Gia tri 0-1, cang cao cang duoc tuoi nhieu.",
            "group": "Canh tac",
            "unit": "0-1",
            "step": 0.01,
        },
        "NPK_Intensity_Total": {
            "label": "Cuong do NPK",
            "description": "Muc dau vao phan bon tong hop.",
            "group": "Canh tac",
            "unit": "chi so",
            "step": 1.0,
        },
        "Irrigation_Buffer_Index": {
            "label": "Chi so dem tuoi",
            "description": "Kha nang dam bao nuoc tuoi quanh khu vuc.",
            "group": "Canh tac",
            "unit": "chi so",
            "step": 0.1,
        },
        "Groundwater_Depletion_Rate": {
            "label": "Toc do suy giam nuoc ngam",
            "description": "Gia tri duong nghia la suy giam nhanh hon.",
            "group": "Thuy van",
            "unit": "chi so",
            "step": 0.01,
        },
        "Rainfall_Anomaly_Ratio": {
            "label": "Ty le lech mua",
            "description": "Do lech mua so voi trang thai binh thuong.",
            "group": "Khi hau",
            "unit": "ratio",
            "step": 0.01,
        },
    }
    editable_features = list(feature_specs.keys())

    def __init__(self, data_path: str | Path, artifacts_dir: str | Path | None = None, time_steps: int = 3) -> None:
        self.data_path = Path(data_path)
        self.time_steps = time_steps
        self.df = self._load_dataset(self.data_path)
        self.feature_cols = self._build_feature_columns(self.df)
        self.years = sorted(self.df["Year"].unique().tolist())
        self.model_type = "scenario_regression"

        self._history_cache: dict[int, pd.DataFrame] = {
            int(code): grp.sort_values("Year").reset_index(drop=True)
            for code, grp in self.df.groupby("Dist Code")
        }
        self._latest_records = {
            int(code): grp.sort_values("Year").iloc[-1]
            for code, grp in self.df.groupby("Dist Code")
        }

        self.global_stats = self._compute_global_feature_stats()
        self.primary_features = self._select_primary_features(limit=8)
        self.metrics = self._backtest_metrics()

    @staticmethod
    def _load_dataset(data_path: Path) -> pd.DataFrame:
        df = pd.read_csv(data_path)
        cols_to_drop = [
            col
            for col in df.columns
            if "Soil" in col or "annual normal rain fall" in col.lower()
        ]
        return df.drop(columns=cols_to_drop, errors="ignore").sort_values(["Dist Code", "Year"]).reset_index(drop=True)

    def _build_feature_columns(self, df: pd.DataFrame) -> list[str]:
        numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        return [col for col in numeric_cols if col not in ["Dist Code", "Year", self.target_col]]

    def _compute_global_feature_stats(self) -> dict[str, dict[str, float]]:
        stats: dict[str, dict[str, float]] = {}
        for feature in self.editable_features:
            series = self.df[feature].astype(float)
            corr = float(self.df[[feature, self.target_col]].corr().iloc[0, 1])
            if np.isnan(corr):
                corr = 0.0
            std = float(series.std())
            stats[feature] = {
                "mean": float(series.mean()),
                "std": std if std > 1e-9 else 1.0,
                "corr": corr,
                "median": float(series.median()),
                "min": float(series.min()),
                "max": float(series.max()),
                "p10": float(series.quantile(0.10)),
                "p90": float(series.quantile(0.90)),
            }
        return stats

    def _select_primary_features(self, limit: int = 8) -> list[str]:
        ranked = sorted(
            self.editable_features,
            key=lambda feature: abs(self.global_stats[feature]["corr"]),
            reverse=True,
        )
        return ranked[:limit]

    @staticmethod
    def _evaluate_metrics(y_true: list[float], y_pred: list[float]) -> dict[str, float]:
        y_true_arr = np.array(y_true)
        y_pred_arr = np.array(y_pred)
        return {
            "r2": round(float(r2_score(y_true_arr, y_pred_arr)), 4),
            "mae": round(float(mean_absolute_error(y_true_arr, y_pred_arr)), 2),
            "rmse": round(float(np.sqrt(mean_squared_error(y_true_arr, y_pred_arr))), 2),
        }

    @staticmethod
    def _district_label(district_code: int) -> str:
        return f"Khu vuc {district_code:03d}"

    @staticmethod
    def _impact_direction(corr: float) -> str:
        if corr > 0.04:
            return "Tang nang suat"
        if corr < -0.04:
            return "Giam nang suat"
        return "Tac dong yeu"

    @staticmethod
    def _importance_band(score: float) -> str:
        if score >= 0.45:
            return "cao"
        if score >= 0.20:
            return "trung binh"
        return "thap"

    def _feature_descriptor(self, feature: str, latest_value: float) -> dict[str, Any]:
        spec = self.feature_specs[feature]
        stat = self.global_stats[feature]
        corr = stat["corr"]
        return {
            "name": feature,
            "label": spec["label"],
            "description": spec["description"],
            "group": spec["group"],
            "unit": spec["unit"],
            "step": spec["step"],
            "default_value": round(float(latest_value), 4),
            "median_value": round(stat["median"], 4),
            "typical_min": round(stat["p10"], 4),
            "typical_max": round(stat["p90"], 4),
            "observed_min": round(stat["min"], 4),
            "observed_max": round(stat["max"], 4),
            "correlation": round(corr, 4),
            "impact_direction": self._impact_direction(corr),
            "importance": round(abs(corr), 4),
            "importance_band": self._importance_band(abs(corr)),
            "is_primary": feature in self.primary_features,
        }

    @staticmethod
    def _history_summary(history: pd.DataFrame, target_col: str) -> dict[str, float | int]:
        yields = history[target_col].astype(float)
        recent_window = yields.tail(min(5, len(yields)))
        recent_average = float(recent_window.mean())
        long_average = float(yields.mean())

        if len(history) >= 6:
            latest_window = float(yields.tail(3).mean())
            previous_window = float(yields.iloc[-6:-3].mean())
            trend_3y = latest_window - previous_window
        elif len(history) >= 3:
            trend_3y = float(yields.tail(3).mean()) - float(yields.head(3).mean())
        else:
            trend_3y = 0.0

        best_idx = int(yields.idxmax())
        worst_idx = int(yields.idxmin())
        return {
            "history_years": int(len(history)),
            "recent_average_yield": round(recent_average, 2),
            "long_term_average_yield": round(long_average, 2),
            "trend_3y": round(float(trend_3y), 2),
            "best_year": int(history.iloc[best_idx]["Year"]),
            "best_yield": round(float(yields.iloc[best_idx]), 2),
            "worst_year": int(history.iloc[worst_idx]["Year"]),
            "worst_yield": round(float(yields.iloc[worst_idx]), 2),
        }

    @staticmethod
    def _climate_history(history: pd.DataFrame) -> list[dict[str, float | int]]:
        rain_cols = ["Rain_June", "Rain_July", "Rain_Aug", "Rain_Sept"]
        temp_cols = ["Tavg_June", "Tavg_July", "Tavg_Aug", "Tavg_Sept"]

        climate = history[["Year", *rain_cols, *temp_cols]].copy()
        climate["rainfall_total"] = climate[rain_cols].sum(axis=1)
        climate["average_temp"] = climate[temp_cols].mean(axis=1)
        return [
            {
                "Year": int(row["Year"]),
                "rainfall_total": round(float(row["rainfall_total"]), 2),
                "average_temp": round(float(row["average_temp"]), 2),
            }
            for _, row in climate.iterrows()
        ]

    def _base_prediction_from_history(self, history: pd.DataFrame) -> float:
        latest_yield = float(history.iloc[-1][self.target_col])
        recent_avg = float(history.tail(min(5, len(history)))[self.target_col].mean())
        if len(history) >= 6:
            last_window = float(history.tail(3)[self.target_col].mean())
            prev_window = float(history.iloc[-6:-3][self.target_col].mean())
            trend = last_window - prev_window
        elif len(history) >= 3:
            trend = float(history.tail(3)[self.target_col].mean()) - float(history.head(3)[self.target_col].mean())
        else:
            trend = 0.0
        return 0.68 * recent_avg + 0.32 * latest_yield + 0.38 * trend

    def _scenario_adjustment_details(self, latest_row: pd.Series, scenario_inputs: dict[str, float]) -> dict[str, Any]:
        feature_adjustment = 0.0
        feature_drivers: list[dict[str, Any]] = []
        rain_features = ["Rain_June", "Rain_July", "Rain_Aug", "Rain_Sept"]
        temp_features = ["Tavg_June", "Tavg_July", "Tavg_Aug", "Tavg_Sept"]

        for feature in self.editable_features:
            baseline = float(latest_row[feature])
            current = float(scenario_inputs.get(feature, baseline))
            delta = current - baseline
            stat = self.global_stats[feature]
            sensitivity = stat["corr"] * 95.0
            effect = (delta / stat["std"]) * sensitivity
            feature_adjustment += effect

            if abs(delta) > 1e-9:
                feature_drivers.append(
                    {
                        "name": feature,
                        "label": self.feature_specs[feature]["label"],
                        "baseline_value": round(baseline, 4),
                        "scenario_value": round(current, 4),
                        "delta_value": round(delta, 4),
                        "effect_on_yield": round(effect, 2),
                        "unit": self.feature_specs[feature]["unit"],
                    }
                )

        baseline_rain = sum(float(latest_row[f]) for f in rain_features)
        current_rain = sum(float(scenario_inputs.get(f, latest_row[f])) for f in rain_features)
        baseline_temp = float(np.mean([float(latest_row[f]) for f in temp_features]))
        current_temp = float(np.mean([float(scenario_inputs.get(f, latest_row[f])) for f in temp_features]))

        rain_std = max(sum(self.global_stats[f]["std"] for f in rain_features), 1.0)
        temp_std = max(np.mean([self.global_stats[f]["std"] for f in temp_features]), 0.1)

        rainfall_adjustment = ((current_rain - baseline_rain) / rain_std) * 45.0
        temperature_adjustment = -((current_temp - baseline_temp) / temp_std) * 35.0

        return {
            "feature_adjustment": feature_adjustment,
            "rainfall_adjustment": rainfall_adjustment,
            "temperature_adjustment": temperature_adjustment,
            "total_adjustment": feature_adjustment + rainfall_adjustment + temperature_adjustment,
            "feature_drivers": sorted(feature_drivers, key=lambda item: abs(item["effect_on_yield"]), reverse=True),
        }

    def _predict_from_history_and_inputs(self, history: pd.DataFrame, scenario_inputs: dict[str, float]) -> float:
        latest_row = history.iloc[-1]
        base = self._base_prediction_from_history(history)
        adjustment = self._scenario_adjustment_details(latest_row, scenario_inputs)["total_adjustment"]

        district_values = history[self.target_col].astype(float)
        lower = max(0.0, float(district_values.quantile(0.05) * 0.85))
        upper = float(district_values.quantile(0.95) * 1.15)
        prediction = float(np.clip(base + adjustment, lower, upper))
        return prediction

    def _backtest_metrics(self) -> dict[str, float]:
        y_true: list[float] = []
        y_pred: list[float] = []

        for _, history in self._history_cache.items():
            if len(history) < 10:
                continue
            for idx in range(5, len(history)):
                past = history.iloc[:idx].reset_index(drop=True)
                current = history.iloc[idx]
                scenario_inputs = {feature: float(current[feature]) for feature in self.editable_features}
                pred = self._predict_from_history_and_inputs(past, scenario_inputs)
                y_pred.append(pred)
                y_true.append(float(current[self.target_col]))

        return self._evaluate_metrics(y_true, y_pred)

    def _scenario_warnings(self, latest_row: pd.Series, scenario_inputs: dict[str, float]) -> dict[str, Any]:
        outside_typical = []
        outside_observed = []

        for feature in self.editable_features:
            baseline = float(latest_row[feature])
            current = float(scenario_inputs[feature])
            if abs(current - baseline) <= 1e-9:
                continue

            stat = self.global_stats[feature]
            payload = {
                "name": feature,
                "label": self.feature_specs[feature]["label"],
                "scenario_value": round(current, 4),
                "typical_min": round(stat["p10"], 4),
                "typical_max": round(stat["p90"], 4),
                "observed_min": round(stat["min"], 4),
                "observed_max": round(stat["max"], 4),
                "unit": self.feature_specs[feature]["unit"],
            }
            if current < stat["min"] or current > stat["max"]:
                outside_observed.append(payload)
            elif current < stat["p10"] or current > stat["p90"]:
                outside_typical.append(payload)

        return {
            "outside_typical_range": outside_typical[:6],
            "outside_observed_range": outside_observed[:6],
            "has_warnings": bool(outside_typical or outside_observed),
        }

    @staticmethod
    def _prediction_band(history: pd.DataFrame, prediction: float, target_col: str) -> dict[str, str]:
        series = history[target_col].astype(float)
        q10 = float(series.quantile(0.10))
        q40 = float(series.quantile(0.40))
        q60 = float(series.quantile(0.60))
        q90 = float(series.quantile(0.90))

        if prediction <= q10:
            return {"level": "rat thap", "label": "Rat thap so voi lich su"}
        if prediction <= q40:
            return {"level": "thap", "label": "Thap hon mat bang lich su"}
        if prediction <= q60:
            return {"level": "trung binh", "label": "Nam trong vung dien hinh"}
        if prediction <= q90:
            return {"level": "cao", "label": "Nghieng ve nhom nang suat cao"}
        return {"level": "rat cao", "label": "Cao hon phan lon cac nam lich su"}

    def _model_commentary(self) -> dict[str, str]:
        r2 = self.metrics["r2"]
        rmse = self.metrics["rmse"]
        avg_yield = float(self.df[self.target_col].mean())
        rmse_ratio = rmse / max(avg_yield, 1.0)

        if r2 >= 0.75:
            reliability = "Backtest kha tot cho bai toan scenario screening."
        elif r2 >= 0.60:
            reliability = "Backtest chap nhan duoc, nen dung de so sanh kich ban hon la doc gia tri tuyet doi."
        else:
            reliability = "Do phu hop con han che, can dung nhu cong cu tham khao."

        if rmse_ratio <= 0.18:
            caution = "Sai so tuong doi thap tren trung binh toan bo tap du lieu."
        elif rmse_ratio <= 0.30:
            caution = "Sai so du bao van dang ke, nen xem them khoang bat dinh."
        else:
            caution = "Sai so du bao kha rong, khong nen xem day la du bao chinh xac theo nghia operational."

        return {"reliability": reliability, "caution": caution}

    def get_overview(self) -> dict[str, Any]:
        kharif_rain_cols = ["Rain_June", "Rain_July", "Rain_Aug", "Rain_Sept"]
        kharif_temp_cols = ["Tavg_June", "Tavg_July", "Tavg_Aug", "Tavg_Sept"]
        commentary = self._model_commentary()
        top_factors = [
            {
                "name": feature,
                "label": self.feature_specs[feature]["label"],
                "group": self.feature_specs[feature]["group"],
                "direction": self._impact_direction(self.global_stats[feature]["corr"]),
                "correlation": round(self.global_stats[feature]["corr"], 4),
                "importance": round(abs(self.global_stats[feature]["corr"]), 4),
            }
            for feature in self.primary_features[:6]
        ]
        return {
            "dataset": {
                "rows": int(len(self.df)),
                "districts": int(self.df["Dist Code"].nunique()),
                "year_min": int(self.df["Year"].min()),
                "year_max": int(self.df["Year"].max()),
                "avg_yield": round(float(self.df[self.target_col].mean()), 2),
                "avg_kharif_rainfall": round(float(self.df[kharif_rain_cols].sum(axis=1).mean()), 2),
                "avg_kharif_temp": round(float(self.df[kharif_temp_cols].mean(axis=1).mean()), 2),
            },
            "model": {
                "type": self.model_type,
                "time_steps": self.time_steps,
                "features": len(self.feature_cols),
                "metrics": self.metrics,
                "reliability": commentary["reliability"],
                "caution": commentary["caution"],
                "summary": (
                    "Mo hinh hien tai la predictor theo lich su + dieu chinh theo bien scenario, "
                    "khong phai file LSTM da train san trong thu muc."
                ),
                "top_factors": top_factors,
            },
        }

    def get_districts(self) -> list[dict[str, Any]]:
        rows = []
        for district_code, grp in self._history_cache.items():
            rows.append(
                {
                    "district_code": district_code,
                    "label": self._district_label(district_code),
                    "latest_year": int(grp["Year"].max()),
                    "avg_yield": round(float(grp[self.target_col].mean()), 2),
                    "latest_yield": round(float(grp.iloc[-1][self.target_col]), 2),
                }
            )
        return sorted(rows, key=lambda item: item["district_code"])

    def get_district_context(self, district_code: int) -> dict[str, Any]:
        district_code = int(district_code)
        if district_code not in self._history_cache:
            raise KeyError(f"District {district_code} not found")

        history = self._history_cache[district_code].copy()
        latest = self._latest_records[district_code]
        history_summary = self._history_summary(history, self.target_col)
        feature_catalog = [
            self._feature_descriptor(feature, float(latest[feature]))
            for feature in self.editable_features
        ]
        primary_features = [item for item in feature_catalog if item["is_primary"]]
        advanced_features = [item for item in feature_catalog if not item["is_primary"]]

        return {
            "district_code": district_code,
            "label": self._district_label(district_code),
            "history": history[["Year", self.target_col]].rename(columns={self.target_col: "yield"}).to_dict(orient="records"),
            "climate_history": self._climate_history(history),
            "latest_year": int(latest["Year"]),
            "latest_yield": round(float(latest[self.target_col]), 2),
            "defaults": {item["name"]: item["default_value"] for item in feature_catalog},
            "summary": history_summary,
            "primary_features": primary_features,
            "advanced_features": advanced_features,
            "editable_features": self.editable_features,
        }

    def predict(self, district_code: int, overrides: dict[str, float] | None = None) -> dict[str, Any]:
        district_code = int(district_code)
        if district_code not in self._history_cache:
            raise KeyError(f"District {district_code} not found")

        history = self._history_cache[district_code].copy().sort_values("Year").reset_index(drop=True)
        latest = history.iloc[-1]
        overrides = overrides or {}

        scenario_inputs: dict[str, float] = {}
        for feature in self.editable_features:
            raw_value = overrides.get(feature, latest[feature])
            try:
                current = float(raw_value)
            except (TypeError, ValueError) as exc:
                raise ValueError(f"Invalid value for {feature}") from exc
            if not np.isfinite(current):
                raise ValueError(f"Invalid value for {feature}")
            scenario_inputs[feature] = current

        base_prediction = self._base_prediction_from_history(history)
        details = self._scenario_adjustment_details(latest, scenario_inputs)
        raw_prediction = base_prediction + details["total_adjustment"]

        district_values = history[self.target_col].astype(float)
        lower_cap = max(0.0, float(district_values.quantile(0.05) * 0.85))
        upper_cap = float(district_values.quantile(0.95) * 1.15)
        predicted_yield = float(np.clip(raw_prediction, lower_cap, upper_cap))

        recent_average_yield = float(history.tail(min(5, len(history)))[self.target_col].mean())
        latest_actual_yield = float(latest[self.target_col])
        history_summary = self._history_summary(history, self.target_col)
        warnings = self._scenario_warnings(latest, scenario_inputs)
        band = self._prediction_band(history, predicted_yield, self.target_col)

        rmse = self.metrics["rmse"]
        lower_bound = max(0.0, predicted_yield - rmse)
        upper_bound = predicted_yield + rmse

        changed_features = [
            feature for feature in self.editable_features
            if abs(float(scenario_inputs[feature]) - float(latest[feature])) > 1e-9
        ]

        return {
            "district_code": district_code,
            "district_label": self._district_label(district_code),
            "prediction_year": int(latest["Year"] + 1),
            "predicted_yield": round(predicted_yield, 2),
            "prediction_interval": {
                "lower": round(lower_bound, 2),
                "upper": round(upper_bound, 2),
            },
            "model_type": self.model_type,
            "recent_average_yield": round(recent_average_yield, 2),
            "latest_actual_yield": round(latest_actual_yield, 2),
            "delta_vs_recent_average": round(predicted_yield - recent_average_yield, 2),
            "delta_vs_latest_actual": round(predicted_yield - latest_actual_yield, 2),
            "history_summary": history_summary,
            "signals": [
                {
                    "label": "Nen lich su",
                    "value": round(base_prediction, 2),
                    "tone": "neutral",
                    "description": "Tu trung binh 5 nam gan nhat, gia tri moi nhat va trend ngan han.",
                },
                {
                    "label": "Dieu chinh tu bien da doi",
                    "value": round(details["feature_adjustment"], 2),
                    "tone": "positive" if details["feature_adjustment"] >= 0 else "negative",
                    "description": "Tong hop tac dong cua cac feature doi so voi nam gan nhat.",
                },
                {
                    "label": "Hieu ung tong mua vu",
                    "value": round(details["rainfall_adjustment"], 2),
                    "tone": "positive" if details["rainfall_adjustment"] >= 0 else "negative",
                    "description": "Bonus/penalty tu tong luong mua thang 6-9.",
                },
                {
                    "label": "Hieu ung nhiet do",
                    "value": round(details["temperature_adjustment"], 2),
                    "tone": "positive" if details["temperature_adjustment"] >= 0 else "negative",
                    "description": "Nhiet do vu cao hon baseline se bi tru diem.",
                },
            ],
            "top_feature_drivers": details["feature_drivers"][:5],
            "changed_features_count": len(changed_features),
            "scenario_warnings": warnings,
            "prediction_band": band,
            "inputs_used": {key: round(value, 4) for key, value in scenario_inputs.items()},
        }
