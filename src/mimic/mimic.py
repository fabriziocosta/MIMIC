"""Main MIMIC estimator."""

from __future__ import annotations

from dataclasses import dataclass, field, fields, is_dataclass
from copy import copy, deepcopy
from datetime import datetime, timezone
import json
import operator
from numbers import Real
from pathlib import Path
import sys
import warnings

import joblib
from joblib import Parallel, delayed
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.impute import SimpleImputer
from sklearn.metrics import pairwise_distances
from sklearn.isotonic import IsotonicRegression
from sklearn.preprocessing import LabelEncoder, OneHotEncoder, StandardScaler
from sklearn.utils.validation import check_is_fitted
from tqdm.auto import tqdm

from .decoders import IdentityDecoder, MixedFeatureDecoder, NeuralConditionalSampler
from ._version import __version__
from .encoders import (
    IdentityEncoder,
    RandomForestPathEncoder,
    ResNetEncoder,
    SharedFeatureGroup,
    SharedResNetEncoder,
    SharedTargetEncoder,
)
from .policies import GenerationPolicy
from .identifiability import ancestor_ranks, REPORT_COLUMNS
from .distances import MixedRecordDistance
from .neighbours import FastNeighborIndex


def _same_categorical_value(left, right) -> bool:
    """Compare scalar categorical values, treating two missing values as equal."""
    left_missing = pd.isna(left)
    right_missing = pd.isna(right)
    if isinstance(left_missing, (bool, np.bool_)) and isinstance(right_missing, (bool, np.bool_)):
        if left_missing or right_missing:
            return bool(left_missing and right_missing)
    try:
        return bool(left == right)
    except (TypeError, ValueError):
        return False


@dataclass
class ContextPreprocessor:
    numeric_columns: list[str] = field(default_factory=list)
    categorical_columns: list[str] = field(default_factory=list)
    include_missing_indicators: bool = True

    def fit(self, X: pd.DataFrame):
        X = pd.DataFrame(X)
        self.numeric_columns_ = [c for c in self.numeric_columns if c in X.columns]
        self.categorical_columns_ = [c for c in self.categorical_columns if c in X.columns]

        if self.numeric_columns_:
            self.numeric_imputer_ = SimpleImputer(strategy="median")
            self.scaler_ = StandardScaler()
            X_num = self.numeric_imputer_.fit_transform(X[self.numeric_columns_])
            self.scaler_.fit(X_num)
        else:
            self.numeric_imputer_ = None
            self.scaler_ = None

        if self.categorical_columns_:
            self.categorical_imputer_ = SimpleImputer(strategy="constant", fill_value="__missing__")
            self.onehot_ = OneHotEncoder(handle_unknown="ignore", sparse_output=True)
            X_cat = self.categorical_imputer_.fit_transform(X[self.categorical_columns_].astype("object"))
            self.onehot_.fit(X_cat)
        else:
            self.categorical_imputer_ = None
            self.onehot_ = None
        return self

    def transform(self, X: pd.DataFrame):
        X = pd.DataFrame(X)
        parts = []
        if self.numeric_columns_:
            X_num = self.numeric_imputer_.transform(X[self.numeric_columns_])
            X_num = self.scaler_.transform(X_num)
            parts.append(sparse.csr_matrix(X_num))
        if self.categorical_columns_:
            X_cat = self.categorical_imputer_.transform(X[self.categorical_columns_].astype("object"))
            parts.append(self.onehot_.transform(X_cat).tocsr())
        if self.include_missing_indicators and (self.numeric_columns_ or self.categorical_columns_):
            missing = X[self.numeric_columns_ + self.categorical_columns_].isna().astype(float).to_numpy()
            parts.append(sparse.csr_matrix(missing))
        if not parts:
            return sparse.csr_matrix((len(X), 0))
        return sparse.hstack(parts, format="csr")


@dataclass
class GlobalContextPreprocessor:
    include_missing_indicators: bool = True

    def fit(self, X: pd.DataFrame, numeric_columns: list[str], categorical_columns: list[str]):
        X = pd.DataFrame(X)
        self.numeric_columns_ = [c for c in numeric_columns if c in X.columns]
        self.categorical_columns_ = [c for c in categorical_columns if c in X.columns]
        self.model_columns_ = self.numeric_columns_ + self.categorical_columns_

        if self.numeric_columns_:
            self.numeric_imputer_ = SimpleImputer(strategy="median")
            self.scaler_ = StandardScaler()
            X_num = self.numeric_imputer_.fit_transform(X[self.numeric_columns_])
            self.scaler_.fit(X_num)
        else:
            self.numeric_imputer_ = None
            self.scaler_ = None

        if self.categorical_columns_:
            self.categorical_imputer_ = SimpleImputer(strategy="constant", fill_value="__missing__")
            self.onehot_ = OneHotEncoder(handle_unknown="ignore", sparse_output=True)
            X_cat = self.categorical_imputer_.fit_transform(X[self.categorical_columns_].astype("object"))
            self.onehot_.fit(X_cat)
        else:
            self.categorical_imputer_ = None
            self.onehot_ = None

        self._build_column_indices()
        return self

    def transform_all(self, X: pd.DataFrame):
        X = pd.DataFrame(X)
        parts = []
        if self.numeric_columns_:
            X_num = self.numeric_imputer_.transform(X[self.numeric_columns_])
            X_num = self.scaler_.transform(X_num)
            parts.append(sparse.csr_matrix(X_num))
        if self.categorical_columns_:
            X_cat = self.categorical_imputer_.transform(X[self.categorical_columns_].astype("object"))
            parts.append(self.onehot_.transform(X_cat).tocsr())
        if self.include_missing_indicators and self.model_columns_:
            missing = X[self.model_columns_].isna().astype(float).to_numpy()
            parts.append(sparse.csr_matrix(missing))
        if not parts:
            return sparse.csr_matrix((len(X), 0))
        return sparse.hstack(parts, format="csr")

    def context_matrix(self, Xp_all, context_columns: list[str]):
        return Xp_all[:, self.encoded_indices_for(context_columns)]

    def encoded_indices_for(self, columns: list[str]):
        indices = []
        for column in columns:
            indices.extend(self.column_indices_.get(column, []))
        return np.asarray(sorted(indices), dtype=int)

    def encoded_indices_without(self, excluded_columns: list[str]):
        excluded = set(excluded_columns)
        columns = [column for column in self.model_columns_ if column not in excluded]
        return self.encoded_indices_for(columns)

    def _build_column_indices(self):
        self.column_indices_ = {column: [] for column in self.model_columns_}
        self.numeric_value_indices_ = {}
        self.categorical_onehot_indices_ = {}
        self.missing_indicator_indices_ = {}

        offset = 0
        for column in self.numeric_columns_:
            idx = np.asarray([offset], dtype=int)
            self.numeric_value_indices_[column] = idx
            self.column_indices_[column].extend(idx.tolist())
            offset += 1

        for column, categories in zip(self.categorical_columns_, getattr(self.onehot_, "categories_", [])):
            width = len(categories)
            idx = np.arange(offset, offset + width, dtype=int)
            self.categorical_onehot_indices_[column] = idx
            self.column_indices_[column].extend(idx.tolist())
            offset += width

        if self.include_missing_indicators:
            for column in self.model_columns_:
                idx = np.asarray([offset], dtype=int)
                self.missing_indicator_indices_[column] = idx
                self.column_indices_[column].extend(idx.tolist())
                offset += 1

        self.column_indices_ = {
            column: np.asarray(indices, dtype=int)
            for column, indices in self.column_indices_.items()
        }
        self.output_dim_ = offset


@dataclass
class BootstrapMember:
    encoder: object
    decoder: MixedFeatureDecoder
    embedding_dim: int


@dataclass
class FeatureModule:
    target_column: str
    task: str
    context_columns: list[str]
    context_indices: np.ndarray
    full_member: BootstrapMember
    members: list[BootstrapMember]
    observed_mask: pd.Series
    label_encoder: LabelEncoder | None = None
    target_scaler: StandardScaler | None = None
    bias: float | None = None
    noise: float | None = None
    classes_: np.ndarray | None = None


@dataclass
class SharedGroupModule:
    name: str
    columns: list[str]
    full_encoder: SharedResNetEncoder
    encoders: list[SharedResNetEncoder]


@dataclass
class NearestNeighborPrivacyFilter:
    enabled: bool = True
    k: int = 5
    min_ambiguous_neighbors: int = 3
    distance_ratio: float = 1.25
    exclude_generation_sources: bool = True
    max_attempt_multiplier: int = 10
    batch_multiplier: int = 3


class MIMIC(BaseEstimator, TransformerMixin):
    """Modular feature-wise estimator for imputation, confidence, and generation."""

    def __init__(
        self,
        columns="auto",
        encoder=None,
        decoder=None,
        policy=None,
        generation_decode_mode: str = "auto",
        mode="factorised",
        level=None,
        capacity: float = 0.25,
        n_bootstrap: int | None = None,
        bootstrap: bool = True,
        random_state: int | None = None,
        n_jobs: int | None = None,
        feature_n_jobs: int | None = 1,
        verbose: bool = False,
        classification_calibration: str = "none",
        regression_calibration: str = "none",
        calibration_interval_levels: tuple[float, ...] = (0.8, 0.9, 0.95),
        shared_feature_groups: dict[str, SharedFeatureGroup] | None = None,
        show_progress: bool = True,
    ):
        self.columns = columns
        self.encoder = encoder
        self.decoder = decoder
        self.policy = policy
        self.generation_decode_mode = generation_decode_mode
        self.mode = mode
        self.level = level
        self.capacity = capacity
        self.n_bootstrap = n_bootstrap
        self.bootstrap = bootstrap
        self.random_state = random_state
        self.n_jobs = n_jobs
        self.feature_n_jobs = feature_n_jobs
        self.verbose = verbose
        self.classification_calibration = classification_calibration
        self.regression_calibration = regression_calibration
        self.calibration_interval_levels = calibration_interval_levels
        self.shared_feature_groups = shared_feature_groups
        self.show_progress = show_progress
        if self.verbose:
            self._verbose_init()

    def fit(self, X, y=None):
        X = self._as_dataframe(X).copy()
        self._validate_schema(X)
        self._resolve_mode_configuration()
        self._validate_shared_feature_groups()
        if not isinstance(self.show_progress, bool):
            raise ValueError("show_progress must be a bool")
        self._verbose_fit_configuration()
        rng = np.random.default_rng(self.random_state)
        self.train_X_ = X.copy()
        self.train_index_ = X.index.copy()
        self.input_dtypes_ = X.dtypes.to_dict()
        self.feature_modules_ = {}
        self.classification_calibrators_ = {}
        self.regression_calibrators_ = {}
        self.calibration_scores_ = []
        feature_specs = []
        for column in self.model_columns_:
            task = self._task_for(column)
            observed_mask = X[column].notna()
            observed_indices = np.flatnonzero(observed_mask.to_numpy())
            if len(observed_indices) < 2:
                raise ValueError(f"Column {column!r} has too few observed rows")
            if task == "classification" and X.loc[observed_mask, column].nunique() < 2:
                raise ValueError(f"Classification column {column!r} needs at least two observed classes")
            if column in self.shared_columns_:
                continue
            if self.bootstrap_:
                bootstrap_samples = [
                    rng.choice(np.arange(len(observed_indices)), size=len(observed_indices), replace=True)
                    for _ in range(self.n_bootstrap_)
                ]
            else:
                bootstrap_samples = []
            feature_specs.append((column, bootstrap_samples))

        self.global_preprocessor_ = GlobalContextPreprocessor(include_missing_indicators=True)
        self.global_preprocessor_.fit(
            X,
            numeric_columns=self.regression_columns_,
            categorical_columns=self.classification_columns_,
        )
        Xp_all = self.global_preprocessor_.transform_all(X)

        fit_progress = tqdm(
            total=len(feature_specs) + len(self.shared_feature_groups_) + 4,
            desc="MIMIC fit",
            disable=not self.show_progress,
        )

        if self.feature_n_jobs in (None, 1):
            fitted_features = []
            for column, bootstrap_samples in feature_specs:
                fit_progress.set_postfix(stage=f"feature {column}")
                fitted_features.append(
                    self._fit_feature_module(
                        X, Xp_all, column=column, bootstrap_samples=bootstrap_samples
                    )
                )
                fit_progress.update(1)
        else:
            fit_progress.set_postfix(stage="parallel features")
            fitted_features = Parallel(n_jobs=self.feature_n_jobs)(
                delayed(self._fit_feature_module)(X, Xp_all, column=column, bootstrap_samples=bootstrap_samples)
                for column, bootstrap_samples in feature_specs
            )
            fit_progress.update(len(feature_specs))
        feature_modules = {column: module for column, module, _data in fitted_features}
        oob_calibration_data = {column: data for column, _module, data in fitted_features}
        self.shared_group_modules_ = {}
        for group_name, group in self.shared_feature_groups_.items():
            fit_progress.set_postfix(stage=f"shared group {group_name}")
            group_modules, group_module, group_oob = self._fit_shared_group(
                X, Xp_all, group_name=group_name, group=group, rng=rng
            )
            feature_modules.update(group_modules)
            self.shared_group_modules_[group_name] = group_module
            oob_calibration_data.update(group_oob)
            fit_progress.update(1)
        self.feature_modules_ = {
            column: feature_modules[column] for column in self.model_columns_
        }

        fit_progress.set_postfix(stage="training embeddings")
        self.train_embeddings_ = self.transform(X)
        fit_progress.update(1)
        self.embedding_slices_ = self._embedding_slices_
        fit_progress.set_postfix(stage="calibration")
        self._fit_calibrators(oob_calibration_data)
        fit_progress.update(1)
        fit_progress.set_postfix(stage="conditional decoders")
        self._fit_conditional_samplers()
        if self.generation_decode_mode_config_ == "joint":
            fit_progress.set_postfix(stage="joint decoder")
            self._fit_joint_decoder()
        elif self.generation_decode_mode_config_ == "energy_joint":
            fit_progress.set_postfix(stage="energy-joint decoder")
            self._fit_energy_joint_decoder()
        fit_progress.update(1)
        self.generation_decode_mode_ = self._resolve_generation_decode_mode()
        self.policy_ = self._new_policy()
        self.policy_.validate()
        fit_progress.set_postfix(stage="neighbours")
        self.neighbour_index_ = self._fit_neighbours(self.train_embeddings_)
        fit_progress.update(1)
        fit_progress.set_postfix(stage="complete")
        fit_progress.close()
        self._verbose_fit_summary()
        return self

    def _fit_shared_group(self, X, Xp_all, *, group_name, group, rng):
        columns = list(group.columns)
        n_rows = len(X)
        n_targets = len(columns)
        target_scalers = {}
        y_scaled = np.full((n_rows, n_targets), np.nan, dtype=np.float32)
        for target_index, column in enumerate(columns):
            observed = X[column].notna().to_numpy()
            scaler = StandardScaler()
            values = X.loc[observed, column].astype(float).to_numpy().reshape(-1, 1)
            scaler.fit(values)
            y_scaled[observed, target_index] = scaler.transform(values).ravel()
            target_scalers[column] = scaler

        value_indices = [
            int(self.global_preprocessor_.numeric_value_indices_[column][0]) for column in columns
        ]
        missing_indices = [
            int(self.global_preprocessor_.missing_indicator_indices_[column][0]) for column in columns
        ]
        full_encoder = self._fit_shared_encoder(
            group,
            Xp_all,
            y_scaled,
            value_indices=value_indices,
            missing_indices=missing_indices,
            encoder_index=0,
            row_ids=np.arange(n_rows),
        )
        full_decoders = {}
        for target_index, column in enumerate(columns):
            observed_rows = np.flatnonzero(np.isfinite(y_scaled[:, target_index]))
            embedding = full_encoder.transform_target(Xp_all[observed_rows], target_index)
            decoder = self._new_decoder()
            decoder.fit_target(column, "regression", embedding, y_scaled[observed_rows, target_index])
            full_decoders[column] = decoder

        bootstrap_encoders = []
        bootstrap_decoders = {column: [] for column in columns}
        oob_errors = {column: [] for column in columns}
        oob_predictions = {column: [] for column in columns}
        oob_true = {column: [] for column in columns}
        if self.bootstrap_:
            for bootstrap_index in range(self.n_bootstrap_):
                sampled_rows = self._shared_bootstrap_rows(y_scaled, rng)
                encoder = self._fit_shared_encoder(
                    group,
                    Xp_all[sampled_rows],
                    y_scaled[sampled_rows],
                    value_indices=value_indices,
                    missing_indices=missing_indices,
                    encoder_index=bootstrap_index + 1,
                    row_ids=sampled_rows,
                )
                bootstrap_encoders.append(encoder)
                oob_rows = np.setdiff1d(np.arange(n_rows), np.unique(sampled_rows))
                for target_index, column in enumerate(columns):
                    observed_sample = np.isfinite(y_scaled[sampled_rows, target_index])
                    train_rows = sampled_rows[observed_sample]
                    embedding = encoder.transform_target(Xp_all[train_rows], target_index)
                    decoder = self._new_decoder()
                    decoder.fit_target(column, "regression", embedding, y_scaled[train_rows, target_index])
                    bootstrap_decoders[column].append(decoder)
                    observed_oob = oob_rows[np.isfinite(y_scaled[oob_rows, target_index])]
                    if len(observed_oob):
                        oob_embedding = encoder.transform_target(Xp_all[observed_oob], target_index)
                        prediction_scaled = decoder.predict_target(column, oob_embedding).astype(float)
                        scaler = target_scalers[column]
                        prediction = self._inverse_regression_target(prediction_scaled, scaler)
                        true = X.iloc[observed_oob][column].astype(float).to_numpy()
                        oob_errors[column].extend((prediction - true).tolist())
                        oob_predictions[column].extend(prediction.tolist())
                        oob_true[column].extend(true.tolist())

        all_context_indices = np.arange(self.global_preprocessor_.output_dim_, dtype=int)
        modules = {}
        calibration = {}
        for target_index, column in enumerate(columns):
            full_member = BootstrapMember(
                encoder=SharedTargetEncoder(full_encoder, target_index),
                decoder=full_decoders[column],
                embedding_dim=full_encoder.output_dim_,
            )
            members = [
                BootstrapMember(
                    encoder=SharedTargetEncoder(encoder, target_index),
                    decoder=decoder,
                    embedding_dim=encoder.output_dim_,
                )
                for encoder, decoder in zip(bootstrap_encoders, bootstrap_decoders[column])
            ]
            errors = oob_errors[column]
            modules[column] = FeatureModule(
                target_column=column,
                task="regression",
                context_columns=list(self.model_columns_),
                context_indices=all_context_indices,
                full_member=full_member,
                members=members,
                observed_mask=X[column].notna(),
                target_scaler=target_scalers[column],
                bias=float(np.mean(errors)) if errors else 0.0,
                noise=float(np.var(errors, ddof=1)) if len(errors) > 1 else 0.0,
            )
            calibration[column] = {
                "task": "regression",
                "predictions": np.asarray(oob_predictions[column], dtype=float),
                "true": np.asarray(oob_true[column], dtype=float),
            }
        return (
            modules,
            SharedGroupModule(
                name=group_name,
                columns=columns,
                full_encoder=full_encoder,
                encoders=bootstrap_encoders,
            ),
            calibration,
        )

    @staticmethod
    def _shared_bootstrap_rows(y_scaled, rng, max_attempts: int = 100):
        n_rows = len(y_scaled)
        for _attempt in range(max_attempts):
            sampled_rows = rng.choice(np.arange(n_rows), size=n_rows, replace=True)
            observed_counts = np.isfinite(y_scaled[sampled_rows]).sum(axis=0)
            if np.all(observed_counts >= 2):
                return sampled_rows
        raise ValueError(
            "Could not draw a row-level shared-group bootstrap with two observed values per target"
        )

    def _fit_shared_encoder(
        self,
        group,
        X,
        y,
        *,
        value_indices,
        missing_indices,
        encoder_index,
        row_ids,
    ):
        encoder = clone(group.encoder)
        if self.random_state is not None and "random_state" in encoder.get_params():
            encoder.set_params(random_state=int(self.random_state + encoder_index))
        return encoder.fit(
            X,
            y,
            value_indices=value_indices,
            missing_indices=missing_indices,
            coordinates=group.coordinates,
            target_chunk_size=group.target_chunk_size,
            row_ids=row_ids,
            show_progress=self.show_progress,
        )

    def _fit_feature_module(self, X: pd.DataFrame, Xp_all, *, column: str, bootstrap_samples: list[np.ndarray]):
        task = self._task_for(column)
        observed_mask = X[column].notna()
        observed_indices = np.flatnonzero(observed_mask.to_numpy())

        context_columns = self._context_columns_for(column)
        context_indices = self.global_preprocessor_.encoded_indices_for(context_columns)
        label_encoder = None
        y_observed = X.loc[observed_mask, column]
        if task == "classification":
            label_encoder = LabelEncoder()
            y_full = label_encoder.fit_transform(y_observed.astype(str))
            classes = label_encoder.classes_
            target_scaler = None
        else:
            target_scaler = StandardScaler()
            y_full = target_scaler.fit_transform(y_observed.astype(float).to_numpy().reshape(-1, 1)).ravel()
            classes = None

        members = []
        oob_errors = []
        oob_regression_predictions = []
        oob_regression_true = []
        oob_class_probabilities = []
        oob_class_true = []
        full_member = self._fit_feature_member(
            Xp_all,
            column=column,
            task=task,
            rows=observed_indices,
            y=y_full,
            context_indices=context_indices,
            encoder_index=0,
        )
        for b, sample_pos in enumerate(bootstrap_samples):
            sample_rows = observed_indices[sample_pos]
            sampled_observed_positions = sample_pos
            sampled_y = y_full[sampled_observed_positions]

            member = self._fit_feature_member(
                Xp_all,
                column=column,
                task=task,
                rows=sample_rows,
                y=sampled_y,
                context_indices=context_indices,
                encoder_index=b + 1,
            )
            members.append(member)

            oob_source = np.setdiff1d(np.arange(len(observed_indices)), np.unique(sampled_observed_positions))
            if len(oob_source):
                oob_rows = observed_indices[oob_source]
                Xp_oob = Xp_all[oob_rows][:, context_indices]
                H_oob = self._to_2d(member.encoder.transform(Xp_oob), width=member.embedding_dim)
                pred = member.decoder.predict_target(column, H_oob)
                if task == "regression":
                    pred_raw = self._inverse_regression_target(pred.astype(float), target_scaler)
                    true_raw = self._inverse_regression_target(y_full[oob_source].astype(float), target_scaler)
                    err = pred_raw - true_raw
                    oob_errors.extend(err.tolist())
                    oob_regression_predictions.extend(pred_raw.tolist())
                    oob_regression_true.extend(true_raw.tolist())
                else:
                    p = self._align_proba_to_classes(
                        member.decoder.predict_proba_target(column, H_oob),
                        member.decoder.models_[column],
                        len(classes),
                    )
                    oob_class_probabilities.append(p)
                    oob_class_true.extend(y_full[oob_source].astype(int).tolist())

        bias = float(np.mean(oob_errors)) if oob_errors else 0.0
        noise = float(np.var(oob_errors, ddof=1)) if len(oob_errors) > 1 else 0.0
        module = FeatureModule(
            target_column=column,
            task=task,
            context_columns=context_columns,
            context_indices=context_indices,
            full_member=full_member,
            members=members,
            observed_mask=observed_mask,
            label_encoder=label_encoder,
            target_scaler=target_scaler,
            bias=bias,
            noise=noise,
            classes_=classes,
        )
        if task == "regression":
            oob_calibration_data = {
                "task": task,
                "predictions": np.asarray(oob_regression_predictions, dtype=float),
                "true": np.asarray(oob_regression_true, dtype=float),
            }
        else:
            oob_calibration_data = {
                "task": task,
                "probabilities": np.vstack(oob_class_probabilities) if oob_class_probabilities else np.empty((0, len(classes))),
                "true": np.asarray(oob_class_true, dtype=int),
            }
        return column, module, oob_calibration_data

    def _fit_feature_member(
        self,
        Xp_all,
        *,
        column: str,
        task: str,
        rows: np.ndarray,
        y: np.ndarray,
        context_indices: np.ndarray,
        encoder_index: int,
    ):
        Xp = Xp_all[rows][:, context_indices]
        encoder = self._new_encoder(task, encoder_index)
        encoder.fit(Xp, y)
        H = self._to_2d(encoder.transform(Xp))
        decoder = self._new_decoder()
        decoder.fit_target(column, task, H, y)
        return BootstrapMember(
            encoder=encoder,
            decoder=decoder,
            embedding_dim=H.shape[1],
        )

    def transform(self, X):
        check_is_fitted(self, "feature_modules_")
        X = self._as_dataframe(X)
        Xp_all = self.global_preprocessor_.transform_all(X)
        parts = []
        self._embedding_slices_ = {}
        start = 0
        for column, module in self.feature_modules_.items():
            Xp = Xp_all[:, module.context_indices]
            block = self._to_2d(
                module.full_member.encoder.transform(Xp),
                width=module.full_member.embedding_dim,
            )
            parts.append(block)
            self._embedding_slices_[column] = slice(start, start + block.shape[1])
            start += block.shape[1]
        return np.hstack(parts) if parts else np.empty((len(X), 0))

    def decode(self, H):
        """Decode embedding rows back into the fitted feature space."""

        check_is_fitted(self, "feature_modules_")
        H = self._to_2d(H)
        expected_width = sum(sl.stop - sl.start for sl in self.embedding_slices_.values())
        if H.shape[1] != expected_width:
            raise ValueError(f"H must have {expected_width} columns, got {H.shape[1]}")
        return self._decode_embeddings(H)

    def impute(self, X, columns=None, return_confidence: bool = False):
        check_is_fitted(self, "feature_modules_")
        X = self._as_dataframe(X).copy()
        target_columns = self._selected_columns(columns, only_missing=True, X=X)
        for column in target_columns:
            pred, _details = self._predict_column(X, column)
            mask = X[column].isna()
            if self.feature_modules_[column].task == "regression":
                X.loc[mask, column] = np.asarray(pred, dtype=float)[mask.to_numpy()]
            else:
                X[column] = X[column].astype(object)
                X.loc[mask, column] = np.asarray(pred, dtype=object)[mask.to_numpy()]
        if return_confidence:
            return X, self.confidence(X, columns=target_columns)
        return X

    def confidence(self, X, columns=None):
        check_is_fitted(self, "feature_modules_")
        X = self._as_dataframe(X)
        rows = []
        for column in self._selected_columns(columns, only_missing=False, X=X):
            pred, details = self._predict_column(X, column)
            module = self.feature_modules_[column]
            for i, idx in enumerate(X.index):
                observed = X.iloc[i][column] if column in X.columns else np.nan
                base = {
                    "row_index": idx,
                    "column": column,
                    "task": module.task,
                    "prediction": pred[i],
                    "observed": observed,
                    "bias": module.bias if module.task == "regression" else np.nan,
                    "variance": details.get("variance", [np.nan] * len(X))[i],
                    "residual": self._residual(observed, pred[i], module.task),
                    "uncertainty": details.get("uncertainty", [np.nan] * len(X))[i],
                    "discrepancy": self._discrepancy(observed, pred[i], module.task),
                    "entropy": details.get("entropy", [np.nan] * len(X))[i],
                    "confidence": details.get("confidence", [np.nan] * len(X))[i],
                    "probabilities": details.get("probabilities", [None] * len(X))[i],
                    "predicted_probability": details.get("predicted_probability", [np.nan] * len(X))[i],
                    "probability_variance": details.get("probability_variance", [np.nan] * len(X))[i],
                    "probability_std": details.get("probability_std", [np.nan] * len(X))[i],
                    "probability_min": details.get("probability_min", [np.nan] * len(X))[i],
                    "probability_max": details.get("probability_max", [np.nan] * len(X))[i],
                    "probability_margin": details.get("probability_margin", [np.nan] * len(X))[i],
                    "vote_counts": details.get("vote_counts", [None] * len(X))[i],
                    "vote_fraction": details.get("vote_fraction", [np.nan] * len(X))[i],
                    "disagreement": details.get("disagreement", [np.nan] * len(X))[i],
                    "top_class": details.get("top_class", [None] * len(X))[i],
                    "second_class": details.get("second_class", [None] * len(X))[i],
                    "noise": module.noise if module.task == "regression" else np.nan,
                }
                intervals = details.get("intervals", {})
                for name, values in intervals.items():
                    base[name] = values[i]
                rows.append(base)
        return pd.DataFrame(rows)

    def calibration_report(self):
        check_is_fitted(self, "calibration_scores_")
        return pd.DataFrame(self.calibration_scores_)

    def sample(
        self,
        n_samples: int,
        condition=None,
        return_trace: bool = False,
        privacy_filter=None,
        *,
        n_iterations: int = 1,
        include_original: bool = False,
        return_identifiability: bool = False,
        exclude_ancestor_top_k: int | None = None,
        ancestor_max_retries: int = 32,
        min_distance_k: int | None = None,
        min_neighbor_distance: float | None = None,
        distance_numeric_weight: float = 0.5,
    ):
        """Generate a final batch of synthetic rows with the fitted model.

        The first iteration draws from the training rows. Later iterations
        draw from the immediately previous synthetic batch, optionally mixed
        with the original training rows. Encoders and decoders are not refit.
        ``return_trace`` appends an internal, per-row anchor-lineage trace.
        ``return_identifiability`` appends an aggregate DataFrame per iteration
        with mean ancestor rank and the percentage tied for nearest. If both
        are requested, return ``(samples, trace, report)`` and include each
        row's rank in the trace. Ranks compare the final decoded rows from
        each pass to all original training rows in the fitted embedding space.
        ``exclude_ancestor_top_k=K`` rejects final decoded rows whose
        original anchor is among their K nearest training rows (including
        ties). None turns the filter off. After the last iteration, draw
        fresh candidates from the same final-round source pool until the
        batch is full. ``ancestor_max_retries`` limits additional draws
        of the remaining slots (zero tries only the initial batch).
        Raise if this budget is exhausted; no short batch is returned.
        The optional report counts final decoded candidates, rejections,
        retry rounds, and all decoded rows across the chain. The trace
        retains rejected attempts and maps accepted candidates to output rows.
        ``min_distance_k`` sets a final-row distance floor to the mean
        distance from each original to its kth other original. Alternatively,
        ``min_neighbor_distance`` sets a positive absolute floor. These use
        exact mixed-type distances from decoded rows to every original.
        A final row must pass both enabled checks. The distance combines
        training-standardized Euclidean RMS with categorical mismatch
        fraction, using ``distance_numeric_weight`` for the numeric block.
        These filters are not a privacy guarantee.
        """
        check_is_fitted(self, "train_embeddings_")
        if isinstance(n_iterations, (bool, np.bool_)):
            raise ValueError("n_iterations must be a positive integer")
        try:
            n_iterations = operator.index(n_iterations)
        except TypeError as exc:
            raise ValueError("n_iterations must be a positive integer") from exc
        if n_iterations < 1:
            raise ValueError("n_iterations must be a positive integer")
        if not isinstance(include_original, (bool, np.bool_)):
            raise ValueError("include_original must be a bool")

        if not isinstance(return_identifiability, (bool, np.bool_)):
            raise ValueError("return_identifiability must be a bool")
        if exclude_ancestor_top_k is not None:
            if isinstance(exclude_ancestor_top_k, (bool, np.bool_)):
                raise ValueError("exclude_ancestor_top_k must be None or a positive integer")
            try:
                exclude_ancestor_top_k = operator.index(exclude_ancestor_top_k)
            except TypeError as exc:
                raise ValueError("exclude_ancestor_top_k must be None or a positive integer") from exc
            if exclude_ancestor_top_k < 1:
                raise ValueError("exclude_ancestor_top_k must be None or a positive integer")
        if min_distance_k is not None and min_neighbor_distance is not None:
            raise ValueError("Choose min_distance_k or min_neighbor_distance, not both")
        distance_enabled = min_distance_k is not None or min_neighbor_distance is not None
        distance = None
        distance_floor = None
        if distance_enabled:
            if min_neighbor_distance is not None and (
                isinstance(min_neighbor_distance, (bool, np.bool_)) or not isinstance(min_neighbor_distance, Real)
                or not np.isfinite(min_neighbor_distance) or min_neighbor_distance <= 0
            ):
                raise ValueError("min_neighbor_distance must be positive and finite")
            distance = MixedRecordDistance(
                self.train_X_, self.regression_columns_, self.classification_columns_,
                numeric_weight=distance_numeric_weight,
            )
            distance_floor = (
                distance.kth_distance_floor(min_distance_k)
                if min_distance_k is not None else float(min_neighbor_distance)
            )
        filter_enabled = exclude_ancestor_top_k is not None or distance_enabled
        if filter_enabled:
            if isinstance(ancestor_max_retries, (bool, np.bool_)):
                raise ValueError("ancestor_max_retries must be a non-negative integer")
            try:
                ancestor_max_retries = operator.index(ancestor_max_retries)
            except TypeError as exc:
                raise ValueError("ancestor_max_retries must be a non-negative integer") from exc
            if ancestor_max_retries < 0:
                raise ValueError("ancestor_max_retries must be a non-negative integer")
        track_lineage = return_trace or return_identifiability or filter_enabled
        if n_iterations == 1 and not track_lineage:
            return self._sample_once(n_samples, condition, False, privacy_filter)

        sampler = copy(self)
        sampler._sampling_privacy_reference = self
        original_count = len(self.train_X_)
        sampler._sampling_original_count = original_count
        originals = np.arange(original_count) if track_lineage else None
        lineage = originals
        traces, report_rows = [], []
        n_generated_total = 0
        seeds = np.random.SeedSequence(self.random_state) if n_iterations > 1 else None
        if seeds is not None:
            seeds.spawn(1)
        for iteration in range(1, n_iterations + 1):
            if iteration > 1:
                sampler.random_state = int(seeds.spawn(1)[0].generate_state(1)[0])
                if not return_identifiability:
                    embeddings = sampler.transform(previous)
                synthetic = previous.copy(deep=False)
                synthetic.index = pd.Index(
                    [("synthetic", iteration - 1, pos) for pos in range(len(previous))],
                    tupleize_cols=False,
                )
                sampler._sampling_original_count = original_count if include_original else 0
                if include_original:
                    sampler.train_X_ = pd.concat([self.train_X_, synthetic], sort=False)
                    sampler.train_embeddings_ = np.vstack([self.train_embeddings_, embeddings])
                    if track_lineage:
                        lineage = np.concatenate([originals, ancestors])
                else:
                    sampler.train_X_ = synthetic
                    sampler.train_embeddings_ = embeddings
                    if track_lineage:
                        lineage = ancestors
                sampler.train_index_ = sampler.train_X_.index
                if len(sampler.train_X_) > 1:
                    sampler.neighbour_index_ = sampler._fit_neighbours(sampler.train_embeddings_)

            result = sampler._sample_once(n_samples, condition, track_lineage, privacy_filter)
            previous, trace = result if track_lineage else (result, None)
            if previous.empty:
                break
            if n_iterations > 1 and condition is not None and not set(condition).issubset(previous.columns):
                raise ValueError("Iterative generation can only condition on modeled columns")
            if filter_enabled and iteration == n_iterations:
                previous, final_trace, stats = sampler._refill_final_filters(
                    previous, trace, lineage, original=self, condition=condition,
                    privacy_filter=privacy_filter, top_k=exclude_ancestor_top_k,
                    max_retries=ancestor_max_retries, return_trace=return_trace,
                    distance=distance, distance_floor=distance_floor,
                    return_identifiability=return_identifiability,
                )
                if return_trace:
                    if n_iterations > 1:
                        final_trace = final_trace.assign(
                            generation_iteration=iteration, source_pool_size=len(sampler.train_X_)
                        )
                    traces.append(final_trace)
                if return_identifiability:
                    report_rows.append(dict(
                        generation_iteration=iteration,
                        n_generated_total=n_generated_total + stats["n_candidates"],
                        **stats,
                    ))
                break

            n_generated_total += len(previous)
            if track_lineage:
                generated = trace["trace_type"].eq("embedding")
                indices = trace.loc[generated, "sample_index"].to_numpy(dtype=int)
                positions = trace.loc[generated, "anchor_position"].to_numpy(dtype=int)
                ancestors = np.empty(len(previous), dtype=np.intp)
                ancestors[indices] = lineage[positions]
                if return_identifiability:
                    embeddings = sampler.transform(previous)
                    ranks = ancestor_ranks(embeddings, self.train_embeddings_, ancestors)
                    row = {
                        "generation_iteration": iteration,
                        "n_samples": len(ranks),
                        "mean_ancestor_rank": float(ranks.mean()),
                        "ancestor_nearest_pct": float(100 * (ranks == 1).mean()),
                    }
                    if filter_enabled:
                        row.update(n_candidates=len(ranks), n_rejected=0, n_retry_rounds=0,
                                   n_generated_total=n_generated_total)
                    report_rows.append(row)
                if return_trace:
                    trace["ancestor_position"] = pd.Series(pd.NA, index=trace.index, dtype="Int64")
                    trace["ancestor_index"] = pd.Series(None, index=trace.index, dtype=object)
                    trace.loc[generated, "ancestor_position"] = ancestors[indices]
                    trace.loc[generated, "ancestor_index"] = self.train_index_.take(ancestors[indices]).to_numpy()
                    if return_identifiability:
                        trace["ancestor_rank"] = pd.Series(pd.NA, index=trace.index, dtype="Int64")
                        trace.loc[generated, "ancestor_rank"] = ranks[indices]
                    if n_iterations > 1:
                        trace = trace.assign(generation_iteration=iteration, source_pool_size=len(sampler.train_X_))
                    traces.append(trace)

        output = [previous]
        if return_trace:
            output.append(pd.concat(traces, ignore_index=True) if traces else pd.DataFrame())
        if return_identifiability:
            columns = (
                (*REPORT_COLUMNS, "n_candidates", "n_rejected", "n_retry_rounds", "n_generated_total")
                if filter_enabled else REPORT_COLUMNS
            )
            if distance_enabled:
                columns = (*columns, "distance_floor", "closest_original_distance_min",
                           "closest_original_distance_mean", "n_rejected_by_distance",
                           "n_rejected_by_ancestor")
            output.append(pd.DataFrame(report_rows, columns=columns))
        return tuple(output) if len(output) > 1 else previous

    def _refill_final_filters(
        self, batch, trace, lineage, *, original, condition, privacy_filter,
        top_k, max_retries, return_trace, return_identifiability, distance, distance_floor,
    ):
        requested = remaining = len(batch)
        if top_k is not None and top_k >= len(original.train_embeddings_):
            raise ValueError(
                f"Cannot fill the batch: exclude_ancestor_top_k={top_k} rejects every possible rank "
                f"against {len(original.train_embeddings_)} training rows."
            )
        kept_batches, kept_ranks, traces = [], [], []
        n_candidates, n_rejected_distance, n_rejected_ancestor = 0, 0, 0
        kept_distances = []
        need_ranks = top_k is not None or return_trace or return_identifiability
        seeds = np.random.SeedSequence(self.random_state)
        seeds.spawn(1)
        for retry in range(max_retries + 1):
            if retry:
                self.random_state = int(seeds.spawn(1)[0].generate_state(1)[0])
                batch, trace = self._sample_once(remaining, condition, True, privacy_filter)
            if need_ranks:
                generated = trace["trace_type"].eq("embedding")
                ids = trace.loc[generated, "sample_index"].to_numpy(dtype=int)
                positions = trace.loc[generated, "anchor_position"].to_numpy(dtype=int)
                ancestors = np.empty(len(batch), dtype=np.intp)
                ancestors[ids] = lineage[positions]
                ranks = ancestor_ranks(self.transform(batch), original.train_embeddings_, ancestors)
            ancestor_ok = ranks > top_k if top_k is not None else np.ones(len(batch), dtype=bool)
            keep = ancestor_ok
            if distance is not None:
                closest = distance.nearest(batch)
                distance_ok = np.isfinite(closest) & (closest >= distance_floor)
                keep = ancestor_ok & distance_ok
                n_rejected_distance += int((~distance_ok).sum())
                n_rejected_ancestor += int((~ancestor_ok).sum())
            count = int(keep.sum())
            if count:
                kept_batches.append(batch.iloc[keep])
                if need_ranks:
                    kept_ranks.append(ranks[keep])
                if distance is not None:
                    kept_distances.append(closest[keep])
            if return_trace:
                trace = trace.copy()
                trace["ancestor_position"] = pd.Series(pd.NA, index=trace.index, dtype="Int64")
                trace["ancestor_index"] = pd.Series(None, index=trace.index, dtype=object)
                trace["ancestor_rank"] = pd.Series(pd.NA, index=trace.index, dtype="Int64")
                trace.loc[generated, "ancestor_position"] = ancestors[ids]
                trace.loc[generated, "ancestor_index"] = original.train_index_.take(ancestors[ids]).to_numpy()
                trace.loc[generated, "ancestor_rank"] = ranks[ids]
                sample_ids = trace["sample_index"].to_numpy(dtype=int)
                output_index = pd.array([pd.NA] * len(batch), dtype="Int64")
                output_index[keep] = np.arange(requested - remaining, requested - remaining + count)
                if top_k is not None:
                    trace["ancestor_filter_accepted"] = pd.array(ancestor_ok[sample_ids], dtype="boolean")
                if distance is not None:
                    trace["closest_original_distance"] = closest[sample_ids]
                    trace["distance_filter_accepted"] = pd.array(distance_ok[sample_ids], dtype="boolean")
                    trace["final_filters_accepted"] = pd.array(keep[sample_ids], dtype="boolean")
                trace["output_index"] = output_index.take(sample_ids)
                trace["ancestor_filter_retry"] = retry
                trace["sample_index"] = sample_ids + n_candidates
                traces.append(trace)
            n_candidates += len(batch)
            remaining -= count
            if not remaining:
                break
        if remaining:
            policy = "Ancestor filter" if distance is None else ("Distance filter" if top_k is None else "Final filters")
            detail = "" if distance is None else (
                f" Distance floor {distance_floor:.6g}: {n_rejected_distance} distance failures"
                f" and {n_rejected_ancestor} ancestor failures (may overlap)."
            )
            raise ValueError(
                f"{policy} kept {requested - remaining} of {requested} requested rows after "
                f"generating {n_candidates} final candidates ({max_retries} retry rounds)."
                f"{detail} Increase ancestor_max_retries, relax the enabled filters, or use more iterations."
            )
        stats = {
            "n_samples": requested, "n_candidates": n_candidates, "n_rejected": n_candidates - requested,
            "n_retry_rounds": retry,
        }
        if need_ranks:
            ranks = np.concatenate(kept_ranks)
            stats.update(mean_ancestor_rank=float(ranks.mean()),
                         ancestor_nearest_pct=float(100 * (ranks == 1).mean()))
        if distance is not None:
            closest = np.concatenate(kept_distances)
            stats.update(distance_floor=distance_floor, closest_original_distance_min=float(closest.min()),
                         closest_original_distance_mean=float(closest.mean()),
                         n_rejected_by_distance=n_rejected_distance, n_rejected_by_ancestor=n_rejected_ancestor)
        return (pd.concat(kept_batches, ignore_index=True),
                pd.concat(traces, ignore_index=True) if return_trace else None,
                stats)

    def _sample_once(self, n_samples, condition, return_trace, privacy_filter):
        check_is_fitted(self, "train_embeddings_")
        self.policy_.validate()
        if isinstance(n_samples, (bool, np.bool_)):
            raise ValueError("n_samples must be a non-negative integer")
        try:
            n_samples = operator.index(n_samples)
        except TypeError as exc:
            raise ValueError("n_samples must be a non-negative integer") from exc
        if n_samples < 0:
            raise ValueError("n_samples must be a non-negative integer")
        if n_samples == 0:
            empty = pd.DataFrame(
                {
                    column: pd.Series(dtype=self.input_dtypes_.get(column, object))
                    for column in self.model_columns_
                }
            )
            if return_trace:
                return empty, pd.DataFrame()
            return empty
        rng = np.random.default_rng(self.random_state)
        H = np.asarray(self.train_embeddings_)
        condition_mask = self._condition_mask(condition)
        anchor_candidates = np.flatnonzero(condition_mask)
        if len(anchor_candidates) == 0:
            raise ValueError("No training rows satisfy the requested generation condition")
        privacy_config = self._resolve_privacy_filter(privacy_filter)
        synth_embeddings, traces = self._sample_embeddings(
            n_samples,
            rng=rng,
            H=H,
            condition=condition,
            condition_mask=condition_mask,
            anchor_candidates=anchor_candidates,
            privacy_filter=privacy_config,
        )

        H_new = np.vstack(synth_embeddings)
        if self.policy_.ambient_displacement:
            X_new = self._decode_ambient_displacements(traces, condition=condition)
        elif self.generation_decode_mode_ == "joint":
            X_new = self._decode_joint_embeddings(H_new)
        elif self.generation_decode_mode_ == "energy_joint":
            X_new, decoder_traces = self._decode_energy_joint_embeddings(
                H_new, rng, return_trace=return_trace
            )
            traces.extend(decoder_traces)
        else:
            X_new = self._decode_embeddings(H_new)
        if condition is not None:
            for column, value in condition.items():
                if column in X_new.columns:
                    X_new[column] = value
        if self.generation_decode_mode_ == "factorised" and not self.policy_.ambient_displacement:
            X_new, cell_traces = self._sample_factorised_decoded(
                H_new,
                X_new,
                condition=condition,
                rng=rng,
                n_passes=3,
                return_trace=return_trace,
            )
            traces.extend(cell_traces)
        if (
            self.generation_decode_mode_ != "energy_joint"
            and self.policy_.method == "displacement"
            and getattr(self.policy_, "categorical_displacement", False)
            and not self.policy_.ambient_displacement
        ):
            gate_rng = np.random.default_rng(np.random.SeedSequence(self.random_state).spawn(1)[0])
            traces = self._apply_categorical_displacement(
                X_new, traces, condition=condition, rng=gate_rng
            )
        X_new = self._restore_sample_schema(X_new)
        if return_trace:
            return X_new, pd.DataFrame(traces)
        return X_new

    def _decode_ambient_displacements(self, traces, *, condition=None):
        """Apply latent-selected A/B/C moves directly to observed feature values."""
        fixed_columns = set(condition or {})
        rng = np.random.default_rng(np.random.SeedSequence(self.random_state))
        rows = []
        for trace in traces:
            anchor_pos = int(trace["anchor_position"])
            from_pos = int(trace["displacement_from_position"])
            to_pos = int(trace["displacement_to_position"])
            probability = float(np.clip(trace["lambda"], 0.0, 1.0))
            row = self.train_X_.iloc[anchor_pos][self.model_columns_].copy()
            categorical_switches = []
            for column in self.regression_columns_:
                if column in fixed_columns:
                    continue
                a = self.train_X_.iloc[anchor_pos][column]
                b = self.train_X_.iloc[from_pos][column]
                c = self.train_X_.iloc[to_pos][column]
                if pd.notna(a) and pd.notna(b) and pd.notna(c):
                    row[column] = float(a) + probability * (float(c) - float(b))
            if self.policy_.categorical_displacement:
                for column in self.classification_columns_:
                    if column in fixed_columns:
                        continue
                    a = self.train_X_.iloc[anchor_pos][column]
                    b = self.train_X_.iloc[from_pos][column]
                    c = self.train_X_.iloc[to_pos][column]
                    if _same_categorical_value(a, b) and rng.random() < probability:
                        row[column] = c
                        if not _same_categorical_value(a, c):
                            categorical_switches.append(column)
            rows.append(row)
            trace["ambient_displacement_applied"] = True
            trace["categorical_displacement_applied"] = bool(self.policy_.categorical_displacement)
            trace["categorical_switches"] = categorical_switches
        X_new = pd.DataFrame(rows, columns=self.model_columns_)
        for column, value in (condition or {}).items():
            if column in X_new.columns:
                X_new[column] = value
        return X_new

    def _apply_categorical_displacement(self, X_new, traces, *, condition, rng):
        """Apply discrete A/B/C displacement to categorical output columns."""
        fixed_columns = set(condition or {})
        for trace in traces:
            if trace.get("trace_type") != "embedding" or trace.get("method") != "displacement":
                continue
            sample_index = int(trace["sample_index"])
            anchor_pos = int(trace["anchor_position"])
            from_pos = int(trace["displacement_from_position"])
            to_pos = int(trace["displacement_to_position"])
            probability = float(np.clip(trace["lambda"], 0.0, 1.0))
            changed = []
            for column in self.classification_columns_:
                if column in fixed_columns or column not in X_new.columns:
                    continue
                value_a = self.train_X_.iloc[anchor_pos][column]
                value_b = self.train_X_.iloc[from_pos][column]
                value_c = self.train_X_.iloc[to_pos][column]
                if not _same_categorical_value(value_a, value_b):
                    value = value_a
                elif rng.random() < probability:
                    value = value_c
                    if not _same_categorical_value(value_a, value_c):
                        changed.append(column)
                else:
                    value = value_a
                X_new.iat[sample_index, X_new.columns.get_loc(column)] = value
            trace["categorical_displacement_applied"] = True
            trace["categorical_switches"] = changed
        return traces

    def save(self, path):
        """Persist a fitted MIMIC model to a local joblib artifact."""
        try:
            check_is_fitted(self, "train_embeddings_")
        except Exception as exc:
            raise ValueError("Cannot save an unfitted MIMIC model") from exc

        output_path = Path(path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        self.persistence_metadata_ = self._persistence_metadata()
        joblib.dump(self, output_path)
        return self

    @classmethod
    def load(cls, path):
        """Load a fitted MIMIC model from a local joblib artifact."""
        model = joblib.load(Path(path))
        if not isinstance(model, cls):
            raise ValueError("Loaded artifact is not a MIMIC model")
        if not hasattr(model, "train_embeddings_"):
            raise ValueError("Loaded MIMIC model is not fitted")
        return model

    def _persistence_metadata(self):
        return {
            "package": "mimic",
            "package_version": __version__,
            "python_version": sys.version.split()[0],
            "saved_at": datetime.now(timezone.utc).isoformat(),
            "model_columns": list(getattr(self, "model_columns_", [])),
            "resolved_mode": getattr(self, "mode_", None),
            "resolved_generation_decode_mode": getattr(self, "generation_decode_mode_", None),
        }

    def _sample_embeddings(
        self,
        n_samples: int,
        *,
        rng,
        H,
        condition,
        condition_mask,
        anchor_candidates,
        privacy_filter,
    ):
        if privacy_filter is None or not privacy_filter.enabled:
            embeddings = []
            traces = []
            for sample_index in range(n_samples):
                h_new, trace, _sources = self._generate_embedding_candidate(
                    sample_index=sample_index,
                    generation_attempt=sample_index,
                    rng=rng,
                    H=H,
                    condition=condition,
                    condition_mask=condition_mask,
                    anchor_candidates=anchor_candidates,
                    privacy_filter_enabled=False,
                )
                embeddings.append(h_new)
                traces.append(trace)
            return embeddings, traces

        max_attempts = max(n_samples, int(np.ceil(n_samples * privacy_filter.max_attempt_multiplier)))
        embeddings = []
        traces = []
        attempt = 0
        while len(embeddings) < n_samples and attempt < max_attempts:
            remaining_attempts = max_attempts - attempt
            remaining_samples = n_samples - len(embeddings)
            batch_size = min(remaining_attempts, max(1, int(np.ceil(remaining_samples * privacy_filter.batch_multiplier))))
            for _ in range(batch_size):
                h_new, trace, sources = self._generate_embedding_candidate(
                    sample_index=len(embeddings),
                    generation_attempt=attempt,
                    rng=rng,
                    H=H,
                    condition=condition,
                    condition_mask=condition_mask,
                    anchor_candidates=anchor_candidates,
                    privacy_filter_enabled=True,
                )
                reference = getattr(self, "_sampling_privacy_reference", self)
                reference_sources = (
                    sources if reference is self else {
                        pos for pos in sources if pos < self._sampling_original_count
                    }
                )
                accepted, metrics = reference._candidate_passes_privacy_filter(
                    h_new, reference_sources, privacy_filter
                )
                trace.update(metrics)
                trace["privacy_filter_accepted"] = bool(accepted)
                if accepted:
                    trace["sample_index"] = len(embeddings)
                    embeddings.append(h_new)
                    traces.append(trace)
                    if len(embeddings) == n_samples:
                        break
                attempt += 1
                if attempt >= max_attempts:
                    break

        if len(embeddings) < n_samples:
            raise ValueError(
                "Nearest-neighbor privacy filter accepted "
                f"{len(embeddings)} of {n_samples} requested samples after {attempt} attempts. "
                "Relax the filter or increase max_attempt_multiplier."
            )
        return embeddings, traces

    @staticmethod
    def _resolve_privacy_filter(privacy_filter):
        if privacy_filter is None or privacy_filter is False:
            return None
        if privacy_filter is True:
            privacy_filter = NearestNeighborPrivacyFilter()
        if not isinstance(privacy_filter, NearestNeighborPrivacyFilter):
            raise ValueError("privacy_filter must be None, a bool, or NearestNeighborPrivacyFilter")
        if privacy_filter.k < 1:
            raise ValueError("privacy_filter.k must be >= 1")
        if privacy_filter.min_ambiguous_neighbors < 1:
            raise ValueError("privacy_filter.min_ambiguous_neighbors must be >= 1")
        if privacy_filter.distance_ratio < 1:
            raise ValueError("privacy_filter.distance_ratio must be >= 1")
        if privacy_filter.max_attempt_multiplier < 1:
            raise ValueError("privacy_filter.max_attempt_multiplier must be >= 1")
        if privacy_filter.batch_multiplier < 1:
            raise ValueError("privacy_filter.batch_multiplier must be >= 1")
        return privacy_filter

    def _generate_embedding_candidate(
        self,
        *,
        sample_index: int,
        generation_attempt: int,
        rng,
        H,
        condition,
        condition_mask,
        anchor_candidates,
        privacy_filter_enabled: bool,
    ):
        anchor_pos = int(rng.choice(anchor_candidates))
        neigh_pos = self._choose_neighbour(anchor_pos, rng, condition_mask=condition_mask)
        lam = float(rng.uniform(*self.policy_.lambda_range))
        base_trace = {
            "trace_type": "embedding",
            "sample_index": sample_index,
            "anchor_position": anchor_pos,
            "lambda": lam,
            "neighbour_mode": self.policy_.neighbour_mode,
            "condition": json.dumps(condition, sort_keys=True) if condition is not None else None,
            "decoder": self._decoder_name(),
            "generation_decode_mode": self.generation_decode_mode,
            "resolved_generation_decode_mode": self.generation_decode_mode_,
            "random_state": self.random_state,
            "privacy_filter_enabled": bool(privacy_filter_enabled),
            "privacy_filter_accepted": True,
            "generation_attempt": generation_attempt,
        }
        if self.policy_.method == "smote":
            h_new = (1.0 - lam) * H[anchor_pos] + lam * H[neigh_pos]
            trace = {
                **base_trace,
                "method": "smote",
                "anchor_index": self.train_index_[anchor_pos],
                "neighbour_index": self.train_index_[neigh_pos],
            }
            sources = {anchor_pos, neigh_pos}
        else:
            from_pos = neigh_pos
            to_pos = self._choose_neighbour(from_pos, rng, condition_mask=condition_mask)
            h_new = H[anchor_pos] + lam * (H[to_pos] - H[from_pos])
            trace = {
                **base_trace,
                "method": "displacement",
                "anchor_index": self.train_index_[anchor_pos],
                "displacement_from_index": self.train_index_[from_pos],
                "displacement_to_index": self.train_index_[to_pos],
                "restriction": "basic",
            }
            trace.update(
                anchor_position=anchor_pos,
                displacement_from_position=from_pos,
                displacement_to_position=to_pos,
            )
            if self.policy_.ambient_displacement:
                trace["displacement_space"] = "ambient"
            else:
                trace["displacement_space"] = "latent"
            sources = {anchor_pos, from_pos, to_pos}
        return h_new, trace, sources

    def _candidate_passes_privacy_filter(self, h_new, source_positions, privacy_filter: NearestNeighborPrivacyFilter):
        train_embeddings = np.asarray(self.train_embeddings_)
        n_train = len(train_embeddings)
        k = min(max(1, int(privacy_filter.k)), n_train)
        distances, indices = self._privacy_neighbour_distances(np.asarray(h_new, dtype=float).reshape(1, -1), k)
        distances = distances[0]
        indices = indices[0].astype(int)
        nearest_distance = float(distances[0])
        kth_distance = float(distances[-1])
        source_positions = set(int(pos) for pos in source_positions)
        generation_source_in_top_k = any(int(idx) in source_positions for idx in indices)
        positive_distances = distances[distances > np.finfo(float).eps]
        baseline_distance = nearest_distance if nearest_distance > np.finfo(float).eps else (
            float(positive_distances[0]) if len(positive_distances) else nearest_distance
        )
        threshold = baseline_distance * float(privacy_filter.distance_ratio)
        eligible = []
        for distance, idx in zip(distances, indices):
            if privacy_filter.exclude_generation_sources and int(idx) in source_positions:
                continue
            if float(distance) <= threshold:
                eligible.append(int(idx))
        ambiguous_count = len(eligible)
        accepted = ambiguous_count >= int(privacy_filter.min_ambiguous_neighbors)
        return accepted, {
            "nearest_distance": nearest_distance,
            "kth_distance": kth_distance,
            "ambiguous_neighbor_count": ambiguous_count,
            "generation_source_in_top_k": bool(generation_source_in_top_k),
        }

    def _privacy_neighbour_distances(self, H_query, k: int):
        return self.neighbour_index_.kneighbors(
            H_query,
            n_neighbors=k,
            return_distance=True,
        )

    def plot(
        self,
        X=None,
        embedding_columns=None,
        color_by=None,
        center=None,
        random_state=None,
        ax=None,
        method="imste",
        imste_n_msts=32,
        imste_gravity_strength=0.1,
        imste_mean_shift_iterations=0,
    ):
        """Plot 2D views of the input data and learned MIMIC embeddings.

        ``method`` selects ``"imste"`` (the default) or ``"mds"``. IMSTE
        learns a layout for the rows supplied to this call; classical MDS is
        retained for compatibility and distance-based views. ``center`` only
        applies when ``method="mds"``. IMSTE uses 32 spanning-tree iterations,
        gravity strength 0.1, and no mean-shift iterations by default. The
        ``imste_*`` arguments change those settings.
        """
        check_is_fitted(self, "feature_modules_")
        import matplotlib.pyplot as plt

        method = str(method).lower()
        if method not in {"imste", "mds"}:
            raise ValueError("method must be 'imste' or 'mds'")

        X = self.train_X_ if X is None else self._as_dataframe(X)
        original = self._plot_original_matrix(X)
        embedding = self._select_embedding_columns(self.transform(X), embedding_columns)
        if method == "imste":
            from imste import IteratedMinimumSpanningTreeEmbedder

            seed = self.random_state if random_state is None else random_state
            if seed is None:
                seed = 42
            orig_xy = IteratedMinimumSpanningTreeEmbedder(
                n_components=2,
                n_msts=imste_n_msts,
                gravity_strength=imste_gravity_strength,
                mean_shift_iterations=imste_mean_shift_iterations,
                random_state=seed,
            ).fit_transform(original)
            emb_xy = IteratedMinimumSpanningTreeEmbedder(
                n_components=2,
                n_msts=imste_n_msts,
                gravity_strength=imste_gravity_strength,
                mean_shift_iterations=imste_mean_shift_iterations,
                random_state=seed,
            ).fit_transform(embedding)
        else:
            orig_xy = self._classical_mds(original, center=center, random_state=random_state)
            emb_xy = self._classical_mds(embedding, center=center, random_state=random_state)

        if ax is None:
            fig, axes = plt.subplots(1, 2, figsize=(11, 4))
        else:
            axes = np.asarray(ax).ravel()
            fig = axes[0].figure
            if len(axes) < 2:
                raise ValueError("ax must contain two axes")

        colors, is_numeric = self._plot_colors(X, color_by)
        method_name = "IMSTE" if method == "imste" else "MDS"
        for axis, xy, title in zip(
            axes[:2],
            [orig_xy, emb_xy],
            [f"Original data {method_name}", f"MIMIC embedding {method_name}"],
        ):
            if colors is None:
                axis.scatter(
                    xy[:, 0], xy[:, 1], s=24,
                    edgecolors="#808080", linewidths=0.25,
                )
            elif is_numeric:
                sc = axis.scatter(
                    xy[:, 0], xy[:, 1], c=colors, s=24,
                    cmap="viridis",
                    edgecolors="#808080", linewidths=0.25,
                )
                fig.colorbar(sc, ax=axis)
            else:
                codes, uniques = pd.factorize(colors.fillna("__missing__"))
                sc = axis.scatter(
                    xy[:, 0], xy[:, 1], c=codes, s=24,
                    cmap="tab10",
                    edgecolors="#808080", linewidths=0.25,
                )
                axis.legend(
                    handles=sc.legend_elements()[0],
                    labels=[str(u) for u in uniques],
                    loc="best",
                    fontsize="small",
                )
            axis.set_title(title)
            axis.set_xlabel(f"{method_name} 1")
            axis.set_ylabel(f"{method_name} 2")
        fig.tight_layout()
        return fig, axes[:2]

    def _select_embedding_columns(self, embedding, embedding_columns):
        if embedding_columns is None:
            return embedding
        if isinstance(embedding_columns, str):
            embedding_columns = [embedding_columns]
        selected = list(embedding_columns)
        unknown = set(selected) - set(self.embedding_slices_)
        if unknown:
            raise ValueError(f"Unknown embedding columns: {sorted(unknown)}")
        if not selected:
            raise ValueError("embedding_columns must contain at least one column")
        indices = np.concatenate(
            [
                np.arange(self.embedding_slices_[column].start, self.embedding_slices_[column].stop)
                for column in selected
            ]
        )
        return embedding[:, indices]

    def _predict_column(self, X: pd.DataFrame, column: str):
        module = self.feature_modules_[column]
        Xp_all = self.global_preprocessor_.transform_all(X)
        prediction_members = self._prediction_members(module)
        if module.task == "regression":
            preds = []
            for member in prediction_members:
                H = self._member_embedding(member, module, X, Xp_all=Xp_all, max_width=member.embedding_dim)
                pred_scaled = member.decoder.predict_target(column, H).astype(float)
                preds.append(self._inverse_regression_target(pred_scaled, module.target_scaler))
            arr = np.vstack(preds)
            mean = arr.mean(axis=0)
            variance = arr.var(axis=0, ddof=1) if arr.shape[0] > 1 else np.zeros(arr.shape[1])
            details = {
                "variance": variance,
                "uncertainty": variance + (module.noise or 0.0),
            }
            if column in getattr(self, "regression_calibrators_", {}):
                intervals = {}
                for level, quantile in self.regression_calibrators_[column]["quantiles"].items():
                    suffix = self._interval_suffix(level)
                    intervals[f"lower_{suffix}"] = mean - quantile
                    intervals[f"upper_{suffix}"] = mean + quantile
                details["intervals"] = intervals
            return mean, details

        probas = []
        votes = []
        for member in prediction_members:
            H = self._member_embedding(member, module, X, Xp_all=Xp_all, max_width=member.embedding_dim)
            p = self._aligned_predict_proba(member, module, column, H)
            probas.append(p)
            votes.append(np.argmax(p, axis=1))
        p_arr = np.stack(probas, axis=0)
        p_mean = p_arr.mean(axis=0)
        p_mean = self._apply_classification_calibrator(column, p_mean)
        pred_codes = np.argmax(p_mean, axis=1)
        pred_labels = module.label_encoder.inverse_transform(pred_codes)
        pred_probs = p_mean[np.arange(len(X)), pred_codes]
        sorted_probs = np.sort(p_mean, axis=1)
        margin = sorted_probs[:, -1] - (sorted_probs[:, -2] if p_mean.shape[1] > 1 else 0.0)
        vote_arr = np.vstack(votes)
        vote_fraction = np.mean(vote_arr == pred_codes[None, :], axis=0)
        eps = 1e-12
        entropy = -np.sum(p_mean * np.log(p_mean + eps), axis=1)

        probabilities = []
        vote_counts = []
        second_class = []
        for i in range(len(X)):
            probabilities.append({str(cls): float(p_mean[i, k]) for k, cls in enumerate(module.classes_)})
            counts = np.bincount(vote_arr[:, i], minlength=len(module.classes_))
            vote_counts.append({str(module.classes_[k]): int(counts[k]) for k in range(len(module.classes_))})
            order = np.argsort(p_mean[i])
            second_class.append(module.classes_[order[-2]] if len(order) > 1 else None)

        class_probs = p_arr[:, np.arange(len(X)), pred_codes]
        prob_var = class_probs.var(axis=0, ddof=1) if p_arr.shape[0] > 1 else np.zeros(len(X))
        details = {
            "variance": prob_var,
            "uncertainty": entropy,
            "entropy": entropy,
            "confidence": pred_probs,
            "probabilities": probabilities,
            "predicted_probability": pred_probs,
            "probability_variance": prob_var,
            "probability_std": np.sqrt(prob_var),
            "probability_min": class_probs.min(axis=0),
            "probability_max": class_probs.max(axis=0),
            "probability_margin": margin,
            "vote_counts": vote_counts,
            "vote_fraction": vote_fraction,
            "disagreement": 1.0 - vote_fraction,
            "top_class": pred_labels,
            "second_class": second_class,
        }
        return pred_labels, details

    def _fit_calibrators(self, oob_calibration_data):
        self.classification_calibrators_ = {}
        self.regression_calibrators_ = {}
        self.calibration_scores_ = []
        for column, data in oob_calibration_data.items():
            if data["task"] == "classification":
                self._fit_classification_calibrator(column, data)
            else:
                self._fit_regression_calibrator(column, data)

    def _fit_classification_calibrator(self, column, data):
        method = self.classification_calibration
        if method == "none":
            return
        probabilities = np.asarray(data["probabilities"], dtype=float)
        y_true = np.asarray(data["true"], dtype=int)
        n_samples = len(y_true)
        module = self.feature_modules_[column]
        if n_samples < max(5, len(module.classes_)):
            self.calibration_scores_.append(
                {"column": column, "task": "classification", "method": method, "status": "skipped_insufficient_oob", "n_oob": n_samples}
            )
            return
        if method == "temperature":
            temperature = self._fit_temperature(probabilities, y_true)
            calibrated = self._temperature_calibrate(probabilities, temperature)
            self.classification_calibrators_[column] = {"method": method, "temperature": temperature}
        else:
            calibrators = []
            calibrated_columns = []
            for class_idx in range(probabilities.shape[1]):
                iso = IsotonicRegression(out_of_bounds="clip")
                y_binary = (y_true == class_idx).astype(float)
                if np.unique(y_binary).size < 2:
                    calibrators.append(None)
                    calibrated_columns.append(probabilities[:, class_idx])
                    continue
                iso.fit(probabilities[:, class_idx], y_binary)
                calibrators.append(iso)
                calibrated_columns.append(iso.predict(probabilities[:, class_idx]))
            calibrated = self._normalize_probabilities(np.vstack(calibrated_columns).T)
            self.classification_calibrators_[column] = {"method": method, "calibrators": calibrators}
        self.calibration_scores_.append(
            {
                "column": column,
                "task": "classification",
                "method": method,
                "status": "fitted",
                "n_oob": n_samples,
                "brier_before": self._multiclass_brier(probabilities, y_true),
                "brier_after": self._multiclass_brier(calibrated, y_true),
                "nll_before": self._multiclass_nll(probabilities, y_true),
                "nll_after": self._multiclass_nll(calibrated, y_true),
            }
        )

    def _fit_regression_calibrator(self, column, data):
        method = self.regression_calibration
        if method == "none":
            return
        predictions = np.asarray(data["predictions"], dtype=float)
        y_true = np.asarray(data["true"], dtype=float)
        n_samples = len(y_true)
        if n_samples < 2:
            self.calibration_scores_.append(
                {"column": column, "task": "regression", "method": method, "status": "skipped_insufficient_oob", "n_oob": n_samples}
            )
            return
        residuals = np.abs(predictions - y_true)
        quantiles = {}
        for level in self.calibration_interval_levels_:
            quantiles[float(level)] = float(np.quantile(residuals, float(level), method="higher"))
        self.regression_calibrators_[column] = {"method": method, "quantiles": quantiles}
        self.calibration_scores_.append(
            {
                "column": column,
                "task": "regression",
                "method": method,
                "status": "fitted",
                "n_oob": n_samples,
                "mean_absolute_oob_residual": float(np.mean(residuals)),
            }
        )

    def _apply_classification_calibrator(self, column, probabilities):
        calibrator = getattr(self, "classification_calibrators_", {}).get(column)
        if calibrator is None:
            return probabilities
        if calibrator["method"] == "temperature":
            return self._temperature_calibrate(probabilities, calibrator["temperature"])
        calibrated_columns = []
        for class_idx, iso in enumerate(calibrator["calibrators"]):
            if iso is None:
                calibrated_columns.append(probabilities[:, class_idx])
            else:
                calibrated_columns.append(iso.predict(probabilities[:, class_idx]))
        return self._normalize_probabilities(np.vstack(calibrated_columns).T)

    @staticmethod
    def _fit_temperature(probabilities, y_true):
        grid = np.exp(np.linspace(np.log(0.25), np.log(8.0), 40))
        scores = [MIMIC._multiclass_nll(MIMIC._temperature_calibrate(probabilities, t), y_true) for t in grid]
        return float(grid[int(np.argmin(scores))])

    @staticmethod
    def _temperature_calibrate(probabilities, temperature):
        clipped = np.clip(np.asarray(probabilities, dtype=float), 1e-12, 1.0)
        logits = np.log(clipped)
        logits = logits / max(float(temperature), 1e-12)
        logits = logits - logits.max(axis=1, keepdims=True)
        exp_logits = np.exp(logits)
        return MIMIC._normalize_probabilities(exp_logits)

    @staticmethod
    def _normalize_probabilities(probabilities):
        arr = np.clip(np.asarray(probabilities, dtype=float), 0.0, np.inf)
        row_sums = arr.sum(axis=1, keepdims=True)
        missing = row_sums.ravel() <= 0
        if np.any(missing):
            arr[missing, :] = 1.0
            row_sums = arr.sum(axis=1, keepdims=True)
        return arr / row_sums

    @staticmethod
    def _multiclass_nll(probabilities, y_true):
        p = np.clip(probabilities[np.arange(len(y_true)), y_true], 1e-12, 1.0)
        return float(-np.mean(np.log(p)))

    @staticmethod
    def _multiclass_brier(probabilities, y_true):
        y = np.zeros_like(probabilities, dtype=float)
        y[np.arange(len(y_true)), y_true] = 1.0
        return float(np.mean(np.sum(np.square(probabilities - y), axis=1)))

    @staticmethod
    def _interval_suffix(level):
        return str(int(round(float(level) * 100)))

    def _member_embedding(
        self,
        member: BootstrapMember,
        module: FeatureModule,
        X: pd.DataFrame,
        Xp_all=None,
        max_width: int | None = None,
    ):
        if Xp_all is None:
            Xp_all = self.global_preprocessor_.transform_all(X)
        Xp = Xp_all[:, module.context_indices]
        return self._to_2d(member.encoder.transform(Xp), width=max_width)

    def _decode_embeddings(self, H):
        data = {}
        for column, module in self.feature_modules_.items():
            sl = self.embedding_slices_[column]
            block = H[:, sl]
            member = module.full_member
            if module.task == "regression":
                b = self._to_2d(block, width=member.embedding_dim)[:, : member.embedding_dim]
                pred_scaled = member.decoder.predict_target(column, b).astype(float)
                data[column] = self._inverse_regression_target(pred_scaled, module.target_scaler)
            else:
                b = self._to_2d(block, width=member.embedding_dim)[:, : member.embedding_dim]
                proba = self._aligned_predict_proba(member, module, column, b)
                pred_codes = np.argmax(proba, axis=1)
                data[column] = module.label_encoder.inverse_transform(pred_codes)
        return pd.DataFrame(data)

    def _fit_conditional_samplers(self):
        for column, module in self.feature_modules_.items():
            sl = self.embedding_slices_[column]
            observed_pos = np.flatnonzero(module.observed_mask.to_numpy())
            if len(observed_pos) == 0:
                continue
            H_context = self._without_slice(self.train_embeddings_[observed_pos], sl)
            y_observed = self.train_X_.iloc[observed_pos][column]
            if module.task == "classification":
                y = module.label_encoder.transform(y_observed.astype(str))
            else:
                y = module.target_scaler.transform(y_observed.astype(float).to_numpy().reshape(-1, 1)).ravel()
            train_indices = self.train_index_[observed_pos].to_numpy()
            member = module.full_member
            if hasattr(member.decoder, "fit_sampler_target"):
                member.decoder.fit_sampler_target(column, module.task, H_context, y, train_indices=train_indices)

    def _fit_joint_decoder(self):
        complete_mask = self.train_X_[self.model_columns_].notna().all(axis=1).to_numpy()
        complete_pos = np.flatnonzero(complete_mask)
        if len(complete_pos) < 2:
            raise ValueError("generation_decode_mode='joint' requires at least two complete modelled training rows")
        prototype = self._joint_decoder_prototype()
        evidence = self._joint_evidence(self.train_embeddings_[complete_pos])
        targets = {}
        target_specs = []
        for column, module in self.feature_modules_.items():
            values = self.train_X_.iloc[complete_pos][column]
            if module.task == "regression":
                targets[column] = module.target_scaler.transform(values.astype(float).to_numpy().reshape(-1, 1)).ravel()
                target_specs.append({"column": column, "task": "regression"})
            else:
                targets[column] = module.label_encoder.transform(values.astype(str))
                target_specs.append({"column": column, "task": "classification", "n_classes": len(module.classes_)})
        self.joint_decoder_ = clone(prototype)
        self.joint_decoder_.fit_joint_decoder(evidence, targets, target_specs)

    def _fit_energy_joint_decoder(self):
        complete_mask = self.train_X_[self.model_columns_].notna().all(axis=1).to_numpy()
        complete_pos = np.flatnonzero(complete_mask)
        if len(complete_pos) < 2:
            raise ValueError("generation_decode_mode='energy_joint' requires at least two complete modelled training rows")
        prototype = self._energy_joint_decoder_prototype()
        evidence = self._joint_evidence(self.train_embeddings_[complete_pos])
        targets = {}
        target_specs = []
        for column, module in self.feature_modules_.items():
            values = self.train_X_.iloc[complete_pos][column]
            if module.task == "regression":
                targets[column] = module.target_scaler.transform(
                    values.astype(float).to_numpy().reshape(-1, 1)
                ).ravel()
                target_specs.append({"column": column, "task": "regression"})
            else:
                targets[column] = module.label_encoder.transform(values.astype(str))
                target_specs.append(
                    {"column": column, "task": "classification", "n_classes": len(module.classes_)}
                )
        self.energy_joint_decoder_ = clone(prototype)
        self.energy_joint_decoder_.fit_energy_joint_decoder(evidence, targets, target_specs)

    def _energy_joint_decoder_prototype(self):
        prototype = None
        for module in self.feature_modules_.values():
            decoder = module.full_member.decoder
            if prototype is None:
                prototype = decoder
            if not hasattr(decoder, "conditional_evidence_target"):
                raise ValueError(
                    "generation_decode_mode='energy_joint' requires NeuralConditionalSampler-style conditional evidence"
                )
        if prototype is None or not hasattr(prototype, "fit_energy_joint_decoder"):
            raise ValueError(
                "generation_decode_mode='energy_joint' requires a decoder that can fit an energy-score joint row decoder"
            )
        return prototype

    def _joint_decoder_prototype(self):
        prototype = None
        for module in self.feature_modules_.values():
            decoder = module.full_member.decoder
            if prototype is None:
                prototype = decoder
            if not hasattr(decoder, "conditional_evidence_target"):
                raise ValueError(
                    "generation_decode_mode='joint' requires NeuralConditionalSampler-style conditional evidence"
                )
        if prototype is None or not hasattr(prototype, "fit_joint_decoder"):
            raise ValueError("generation_decode_mode='joint' requires a decoder that can fit a joint row decoder")
        return prototype

    def _joint_evidence(self, H):
        blocks = []
        for column, module in self.feature_modules_.items():
            H_context = self._without_slice(H, self.embedding_slices_[column])
            member = module.full_member
            if not hasattr(member.decoder, "conditional_evidence_target"):
                raise ValueError(
                    "generation_decode_mode='joint' requires NeuralConditionalSampler-style conditional evidence"
                )
            blocks.append(member.decoder.conditional_evidence_target(column, module.task, H_context))
        return np.hstack(blocks)

    def _decode_joint_embeddings(self, H):
        check_is_fitted(self, "joint_decoder_")
        predictions = self.joint_decoder_.predict_joint(self._joint_evidence(H))
        data = {}
        for column, module in self.feature_modules_.items():
            pred = predictions[column]
            if module.task == "regression":
                data[column] = self._inverse_regression_target(pred, module.target_scaler)
            else:
                data[column] = module.label_encoder.inverse_transform(np.asarray(pred, dtype=int))
        return pd.DataFrame(data)

    def _decode_energy_joint_embeddings(self, H, rng, return_trace: bool = False):
        check_is_fitted(self, "energy_joint_decoder_")
        predictions, details = self.energy_joint_decoder_.sample_energy_joint(
            self._joint_evidence(H), rng, return_trace=True
        )
        data = {}
        for column, module in self.feature_modules_.items():
            pred = predictions[column]
            if module.task == "regression":
                data[column] = self._inverse_regression_target(pred, module.target_scaler)
            else:
                data[column] = module.label_encoder.inverse_transform(np.asarray(pred, dtype=int))
        traces = []
        if return_trace:
            for detail in details:
                traces.append(
                    {
                        "trace_type": "decoder",
                        "sample_index": detail["sample_index"],
                        "method": "energy_joint",
                        "decoder": self.energy_joint_decoder_.__class__.__name__,
                        "resolved_generation_decode_mode": "energy_joint",
                        "noise_seed": detail["noise_seed"],
                        "energy_score_at_fit": detail["energy_score_at_fit"],
                    }
                )
        return pd.DataFrame(data), traces

    def _has_stochastic_decoders(self):
        for column, module in self.feature_modules_.items():
            member = module.full_member
            if hasattr(member.decoder, "can_sample_target") and member.decoder.can_sample_target(column):
                return True
        return False

    def _sample_factorised_decoded(self, H, X, condition, rng, n_passes: int, return_trace: bool):
        X = X.copy()
        condition = condition or {}
        traces = []
        for sampling_pass in range(n_passes):
            for column, module in self.feature_modules_.items():
                if column in condition:
                    X[column] = condition[column]
                    continue
                member_index, member = self._sampleable_member(module, column, rng)
                if member is None:
                    continue
                H_context = self._without_slice(H, self.embedding_slices_[column])
                sampled, sample_traces = member.decoder.sample_target(
                    column,
                    module.task,
                    H_context,
                    rng,
                    return_trace=True,
                )
                if module.task == "regression":
                    values = self._inverse_regression_target(sampled, module.target_scaler)
                    X[column] = values
                else:
                    codes = np.asarray(sampled, dtype=int)
                    values = module.label_encoder.inverse_transform(codes)
                    X[column] = values
                if return_trace:
                    for row_pos, detail in enumerate(sample_traces):
                        trace = {
                            "trace_type": "cell",
                            "sample_index": row_pos,
                            "method": "factorised_conditional",
                            "sweep": sampling_pass,
                            "column": column,
                            "task": module.task,
                            "sampled_value": X.iloc[row_pos][column],
                            "conditioning": "z_minus_j",
                            "embedding_slice_start": self.embedding_slices_[column].start,
                            "embedding_slice_stop": self.embedding_slices_[column].stop,
                            "member_index": member_index,
                            "condition": json.dumps(condition, sort_keys=True) if condition else None,
                            "decoder": member.decoder.__class__.__name__,
                            "generation_decode_mode": self.generation_decode_mode,
                            "resolved_generation_decode_mode": self.generation_decode_mode_,
                        }
                        trace.update(detail)
                        traces.append(trace)
        for column, value in condition.items():
            if column in X.columns:
                X[column] = value
        return X, traces

    def _sampleable_member(self, module: FeatureModule, column: str, rng):
        member = module.full_member
        if not hasattr(member.decoder, "can_sample_target") or not member.decoder.can_sample_target(column):
            return None, None
        return -1, member

    @staticmethod
    def _prediction_members(module: FeatureModule):
        return module.members if module.members else [module.full_member]

    @staticmethod
    def _without_slice(H, sl):
        return np.hstack([H[:, : sl.start], H[:, sl.stop :]])

    def _aligned_predict_proba(self, member: BootstrapMember, module: FeatureModule, column: str, H):
        proba = member.decoder.predict_proba_target(column, H)
        model = member.decoder.models_[column]
        return self._align_proba_to_classes(proba, model, len(module.classes_))

    @staticmethod
    def _align_proba_to_classes(proba, model, n_classes: int):
        model_classes = getattr(model, "classes_", np.arange(proba.shape[1]))
        if len(model_classes) == n_classes and np.array_equal(model_classes, np.arange(n_classes)):
            return proba
        aligned = np.zeros((proba.shape[0], n_classes), dtype=float)
        for local_idx, class_code in enumerate(model_classes):
            aligned[:, int(class_code)] = proba[:, local_idx]
        row_sums = aligned.sum(axis=1)
        missing = row_sums == 0
        if np.any(missing):
            aligned[missing, :] = 1.0 / n_classes
            row_sums = aligned.sum(axis=1)
        return aligned / row_sums[:, None]

    def _inverse_regression_target(self, values, target_scaler):
        arr = np.asarray(values, dtype=float).reshape(-1, 1)
        if target_scaler is None:
            return arr.ravel()
        return target_scaler.inverse_transform(arr).ravel()

    def _validate_schema(self, X: pd.DataFrame):
        self.columns_ = list(X.columns)
        if self.columns is None or self.columns == "auto":
            (
                self.ignore_columns_,
                self.regression_columns_,
                self.classification_columns_,
            ) = self._infer_columns(X)
        else:
            if not isinstance(self.columns, dict):
                raise ValueError(
                    "columns must be 'auto' or a mapping with 'ignore', 'regression', and 'classification' lists"
                )
            allowed = {"ignore", "regression", "classification"}
            unknown_keys = set(self.columns) - allowed
            if unknown_keys:
                raise ValueError("columns must only contain 'ignore', 'regression', and 'classification'")
            self.ignore_columns_ = list(self.columns.get("ignore", []))
            self.regression_columns_ = list(self.columns.get("regression", []))
            self.classification_columns_ = list(self.columns.get("classification", []))

        declared = set(self.ignore_columns_) | set(self.regression_columns_) | set(self.classification_columns_)
        missing = declared - set(X.columns)
        if missing:
            raise ValueError(f"Declared columns not present in X: {sorted(missing)}")
        overlap = (set(self.ignore_columns_) & set(self.regression_columns_)) | (
            set(self.ignore_columns_) & set(self.classification_columns_)
        ) | (set(self.regression_columns_) & set(self.classification_columns_))
        if overlap:
            raise ValueError(f"Columns cannot appear in multiple roles: {sorted(overlap)}")
        task_columns = set(self.regression_columns_) | set(self.classification_columns_)
        self.model_columns_ = [c for c in X.columns if c in task_columns]
        unassigned = set(X.columns) - declared
        if unassigned:
            raise ValueError(f"Every non-ignored column needs a task: {sorted(unassigned)}")
        if not self.model_columns_:
            raise ValueError("At least one modelled column is required")

    def _validate_shared_feature_groups(self):
        groups = {} if self.shared_feature_groups is None else self.shared_feature_groups
        if not isinstance(groups, dict):
            raise ValueError("shared_feature_groups must be a mapping of names to SharedFeatureGroup objects")
        shared_columns = set()
        validated = {}
        for name, group in groups.items():
            if not isinstance(name, str) or not name:
                raise ValueError("shared feature group names must be non-empty strings")
            if not isinstance(group, SharedFeatureGroup):
                raise ValueError(f"Shared group {name!r} must be a SharedFeatureGroup")
            columns = list(group.columns)
            if not columns:
                raise ValueError(f"Shared group {name!r} must contain at least one column")
            if len(columns) != len(set(columns)):
                raise ValueError(f"Shared group {name!r} contains duplicate columns")
            unknown = set(columns) - set(self.model_columns_)
            if unknown:
                raise ValueError(f"Shared group {name!r} contains unknown columns: {sorted(unknown)}")
            non_regression = set(columns) - set(self.regression_columns_)
            if non_regression:
                raise ValueError(
                    f"Shared group {name!r} only supports regression columns: {sorted(non_regression)}"
                )
            overlap = shared_columns & set(columns)
            if overlap:
                raise ValueError(f"Columns cannot appear in multiple shared groups: {sorted(overlap)}")
            if not isinstance(group.encoder, SharedResNetEncoder):
                raise ValueError(f"Shared group {name!r} requires a SharedResNetEncoder")
            coordinates = group.coordinates
            if coordinates is not None:
                array = np.asarray(coordinates)
                if array.ndim != 2 or array.shape[0] != len(columns):
                    raise ValueError(
                        f"Shared group {name!r} coordinates must have one row per column"
                    )
                if not np.isfinite(array.astype(float)).all():
                    raise ValueError(f"Shared group {name!r} coordinates must be finite")
            if not isinstance(group.target_chunk_size, (int, np.integer)) or int(group.target_chunk_size) <= 0:
                raise ValueError(f"Shared group {name!r} target_chunk_size must be positive")
            shared_columns.update(columns)
            validated[name] = group
        self.shared_feature_groups_ = validated
        self.shared_columns_ = shared_columns

    def _infer_columns(self, X: pd.DataFrame):
        ignore_columns = []
        regression_columns = []
        classification_columns = []
        for column in X.columns:
            series = X[column]
            non_null = series.dropna()
            if self._is_auto_ignore_column(column, non_null):
                ignore_columns.append(column)
            elif pd.api.types.is_numeric_dtype(series) and not self._is_small_integer_set(non_null):
                regression_columns.append(column)
            else:
                classification_columns.append(column)
        return ignore_columns, regression_columns, classification_columns

    def _is_auto_ignore_column(self, column, non_null: pd.Series):
        if self._is_id_like_name(column):
            return True
        n = len(non_null)
        if n < 2:
            return False
        return non_null.nunique(dropna=True) / n >= 0.95

    @staticmethod
    def _is_id_like_name(column):
        name = str(column).strip().lower()
        return (
            name == "id"
            or name.endswith("_id")
            or name.endswith("-id")
            or name.endswith(" id")
            or "identifier" in name
        )

    @staticmethod
    def _is_small_integer_set(non_null: pd.Series):
        if len(non_null) == 0:
            return False
        values = pd.to_numeric(non_null, errors="coerce")
        if values.isna().any():
            return False
        arr = values.to_numpy(dtype=float)
        if not np.all(np.isclose(arr, np.round(arr))):
            return False
        unique_count = len(pd.unique(arr))
        return 2 <= unique_count <= 10

    def _new_context_preprocessor(self, context_columns):
        numeric = [c for c in context_columns if c in self.regression_columns_]
        categorical = [c for c in context_columns if c in self.classification_columns_]
        return ContextPreprocessor(numeric_columns=numeric, categorical_columns=categorical)

    def _context_columns_for(self, column: str):
        encoder = getattr(self, "encoder_", self.encoder)
        if getattr(encoder, "include_target_context", False):
            return list(self.model_columns_)
        return [c for c in self.model_columns_ if c != column]

    def _restore_sample_schema(self, X: pd.DataFrame):
        X = X.copy()
        ordered = [c for c in self.model_columns_ if c in X.columns]
        X = X[ordered]
        for column in ordered:
            dtype = self.input_dtypes_.get(column)
            if dtype is None:
                continue
            if column in self.regression_columns_ and pd.api.types.is_integer_dtype(dtype):
                X[column] = np.rint(pd.to_numeric(X[column], errors="coerce")).astype(dtype)
            elif column in self.regression_columns_ and pd.api.types.is_bool_dtype(dtype):
                X[column] = X[column].astype(bool).astype(dtype)
            elif column in self.classification_columns_:
                try:
                    X[column] = X[column].astype(dtype)
                except (TypeError, ValueError):
                    pass
        return X

    def _new_encoder(self, task: str, bootstrap_index: int):
        encoder = self.encoder_
        encoder = clone(encoder)
        params = encoder.get_params()
        updates = {}
        if "task" in params:
            updates["task"] = task
        if "random_state" in params and self.random_state is not None:
            updates["random_state"] = int(self.random_state + bootstrap_index)
        if "n_jobs" in params and self.n_jobs is not None:
            updates["n_jobs"] = self.n_jobs
        if updates:
            encoder.set_params(**updates)
        return encoder

    def _new_decoder(self):
        return clone(self.decoder_)

    def _new_policy(self):
        return deepcopy(self.policy_config_)

    def _resolve_mode_configuration(self):
        self._validate_calibration_configuration()
        if not isinstance(self.bootstrap, bool):
            raise ValueError("bootstrap must be a bool")
        mode_name = self._resolve_mode_name()
        capacity = self._validate_capacity(self.capacity)
        preset_params = self._capacity_parameters(capacity)
        self.mode_ = mode_name
        self.level_ = self._mode_to_level(mode_name)
        self.capacity_ = capacity
        self.capacity_parameters_ = preset_params

        requested_bootstrap = preset_params["n_bootstrap"] if self.n_bootstrap is None else self.n_bootstrap
        self.bootstrap_ = bool(self.bootstrap)
        self.n_bootstrap_ = int(requested_bootstrap) if self.bootstrap_ else 0
        self.policy_config_ = self.policy if self.policy is not None else self._default_generation_policy()
        preset_encoder, preset_decoder, preset_mode = self._preset_components(mode_name, preset_params)

        self.encoder_ = self.encoder if self.encoder is not None else preset_encoder
        self.decoder_ = self.decoder if self.decoder is not None else preset_decoder
        use_preset_decoder = self.decoder is None
        self.generation_decode_mode_config_ = self.generation_decode_mode
        if self.generation_decode_mode == "auto" and mode_name is not None and use_preset_decoder:
            self.generation_decode_mode_config_ = preset_mode

    def _resolve_mode_name(self):
        mode_name = self._normalize_mode(self.mode, argument_name="mode")
        level_name = self._normalize_mode(self.level, argument_name="level") if self.level is not None else None
        if level_name is not None:
            if mode_name is not None and mode_name != "joint" and mode_name != level_name:
                raise ValueError("mode and level specify different presets")
            return level_name
        return mode_name

    @classmethod
    def _normalize_mode(cls, value, argument_name: str = "mode"):
        if value is None:
            return None
        numeric_modes = {
            0: "identity",
            1: "direct",
            2: "factorised",
            3: "joint",
            4: "energy_joint",
        }
        string_modes = {
            "0": "identity",
            "1": "direct",
            "2": "factorised",
            "3": "joint",
            "4": "energy_joint",
            "identity": "identity",
            "direct": "direct",
            "deterministic": "direct",
            "factorised": "factorised",
            "factorized": "factorised",
            "probabilistic": "factorised",
            "joint": "joint",
            "energyjoint": "energy_joint",
            "energy": "energy_joint",
        }
        if isinstance(value, (int, np.integer)) and not isinstance(value, bool):
            if int(value) in numeric_modes:
                return numeric_modes[int(value)]
        if isinstance(value, str):
            key = value.strip().lower().replace("-", "_")
            key = key.replace("_", "")
            if key in string_modes:
                return string_modes[key]
        raise ValueError(
            f"{argument_name} must be one of 0, 1, 2, 3, 4, 'identity', 'direct', "
            "'factorised', 'joint', or 'energy_joint'"
        )

    @staticmethod
    def _mode_to_level(mode_name):
        if mode_name is None:
            return None
        return {
            "identity": 0,
            "direct": 1,
            "factorised": 2,
            "joint": 3,
            "energy_joint": 4,
        }[mode_name]

    @staticmethod
    def _validate_capacity(capacity):
        try:
            value = float(capacity)
        except (TypeError, ValueError) as exc:
            raise ValueError("capacity must be a number between 0 and 1") from exc
        if not 0.0 <= value <= 1.0:
            raise ValueError("capacity must be between 0 and 1")
        return value

    def _validate_calibration_configuration(self):
        if self.classification_calibration not in {"none", "temperature", "isotonic"}:
            raise ValueError("classification_calibration must be one of 'none', 'temperature', or 'isotonic'")
        if self.regression_calibration not in {"none", "conformal"}:
            raise ValueError("regression_calibration must be one of 'none' or 'conformal'")
        try:
            levels = tuple(float(level) for level in self.calibration_interval_levels)
        except (TypeError, ValueError) as exc:
            raise ValueError("calibration_interval_levels must contain values between 0 and 1") from exc
        if not levels or any(level <= 0.0 or level >= 1.0 for level in levels):
            raise ValueError("calibration_interval_levels must contain values strictly between 0 and 1")
        self.calibration_interval_levels_ = levels

    @classmethod
    def _capacity_parameters(cls, capacity: float):
        return {
            "embedding_dim": cls._scale_int(capacity, 1, 128),
            "hidden_dim": cls._scale_int(capacity, 8, 128),
            "n_layers": cls._scale_int(capacity, 1, 8),
            "max_epochs": cls._scale_int(capacity, 10, 300),
            "patience": cls._scale_int(capacity, 2, 30),
            "batch_size": cls._scale_int(capacity, 32, 256),
            "n_components": cls._scale_int(capacity, 1, 8),
            "n_bootstrap": cls._scale_int(capacity, 1, 5),
            "dropout": cls._scale_float(capacity, 0.0, 0.2),
            "learning_rate": cls._scale_log(capacity, 3e-3, 3e-4),
            "weight_decay": cls._scale_log(capacity, 1e-6, 1e-3),
        }

    def _capacity_resnet_encoder(self, params):
        return ResNetEncoder(
            embedding_dim=params["embedding_dim"],
            hidden_dim=params["hidden_dim"],
            n_layers=params["n_layers"],
            dropout=params["dropout"],
            learning_rate=params["learning_rate"],
            weight_decay=params["weight_decay"],
            batch_size=params["batch_size"],
            max_epochs=params["max_epochs"],
            patience=params["patience"],
            random_state=self.random_state,
        )

    def _capacity_neural_decoder(self, params):
        return NeuralConditionalSampler(
            n_components=params["n_components"],
            hidden_dim=params["hidden_dim"],
            n_layers=params["n_layers"],
            dropout=params["dropout"],
            learning_rate=params["learning_rate"],
            weight_decay=params["weight_decay"],
            batch_size=params["batch_size"],
            max_epochs=params["max_epochs"],
            patience=params["patience"],
            random_state=self.random_state,
        )

    @staticmethod
    def _scale_int(capacity: float, low: int, high: int):
        return int(round(low + capacity * (high - low)))

    @staticmethod
    def _scale_float(capacity: float, low: float, high: float):
        return float(low + capacity * (high - low))

    @staticmethod
    def _scale_log(capacity: float, low: float, high: float):
        return float(np.exp(np.log(low) + capacity * (np.log(high) - np.log(low))))

    def _resolve_generation_decode_mode(self):
        valid_modes = {"auto", "direct", "factorised", "joint", "energy_joint"}
        mode = self.generation_decode_mode_config_
        if mode not in valid_modes:
            raise ValueError(
                "generation_decode_mode must be one of 'auto', 'direct', 'factorised', 'joint', or 'energy_joint'"
            )
        if mode == "joint":
            if not hasattr(self, "joint_decoder_") or not self.joint_decoder_.can_predict_joint():
                raise ValueError("generation_decode_mode='joint' requires a fitted neural joint row decoder")
            return "joint"
        if mode == "energy_joint":
            if (
                not hasattr(self, "energy_joint_decoder_")
                or not self.energy_joint_decoder_.can_sample_energy_joint()
            ):
                raise ValueError(
                    "generation_decode_mode='energy_joint' requires a fitted stochastic energy-score row decoder"
                )
            return "energy_joint"
        has_stochastic = self._has_stochastic_decoders()
        if mode == "factorised" and not has_stochastic:
            raise ValueError(
                "generation_decode_mode='factorised' requires a decoder that supports conditional sampling."
            )
        if mode == "auto":
            return "factorised" if has_stochastic else "direct"
        return mode

    def _task_for(self, column: str):
        if column in self.regression_columns_:
            return "regression"
        if column in self.classification_columns_:
            return "classification"
        raise KeyError(column)

    def _selected_columns(self, columns, only_missing: bool, X: pd.DataFrame):
        if columns is None:
            cols = [c for c in self.model_columns_ if (not only_missing or X[c].isna().any())]
        else:
            cols = list(columns)
        unknown = set(cols) - set(self.model_columns_)
        if unknown:
            raise ValueError(f"Unknown modelled columns: {sorted(unknown)}")
        return cols

    def _fit_neighbours(self, H):
        return FastNeighborIndex(
            H,
            n_neighbors=max(1, self.policy_.n_neighbors),
            random_state=self.random_state,
        )

    def _condition_mask(self, condition):
        if condition is None:
            return np.ones(len(self.train_X_), dtype=bool)
        if not isinstance(condition, dict):
            raise ValueError("condition must be a mapping of column names to required values")
        mask = np.ones(len(self.train_X_), dtype=bool)
        for column, value in condition.items():
            if column not in self.train_X_.columns:
                raise ValueError(f"Unknown condition column: {column!r}")
            mask &= self.train_X_[column].astype(object).eq(value).to_numpy()
        return mask

    def _choose_neighbour(self, pos: int, rng, condition_mask=None):
        candidates = [int(i) for i in self._training_neighbours_for(pos)]
        if condition_mask is not None:
            conditioned = [c for c in candidates if condition_mask[c]]
            candidates = conditioned or candidates
        if self.policy_.neighbour_mode == "mutual":
            mutual = []
            for c in candidates:
                if pos in self._training_neighbours_for(c):
                    mutual.append(c)
            candidates = mutual or candidates
        if not candidates:
            return pos
        return int(rng.choice(candidates))

    def _training_neighbours_for(self, pos: int):
        if len(self.train_X_) == 1:
            return []
        index = self.neighbour_index_
        if hasattr(index, "training_neighbors"):
            return index.training_neighbors(pos)
        # Continue to support fitted models saved before the approximate-index
        # adapter was introduced; older artifacts store sklearn's index here.
        _distances, indices = index.kneighbors(
            self.train_embeddings_[[pos]], return_distance=True
        )
        return [int(neighbor) for neighbor in indices[0] if int(neighbor) != int(pos)]

    def _plot_original_matrix(self, X):
        cols = [c for c in self.model_columns_ if c in X.columns]
        prep = ContextPreprocessor(
            numeric_columns=[c for c in cols if c in self.regression_columns_],
            categorical_columns=[c for c in cols if c in self.classification_columns_],
        )
        return prep.fit(X[cols]).transform(X[cols]).toarray()

    def _classical_mds(self, X, center=None, random_state=None):
        X = np.asarray(X, dtype=float)
        if len(X) == 0:
            return np.empty((0, 2))
        c = self._resolve_center(X, center, random_state)
        Xc = X - c
        D2 = pairwise_distances(Xc, metric="euclidean", squared=True)
        n = D2.shape[0]
        J = np.eye(n) - np.ones((n, n)) / n
        B = -0.5 * J @ D2 @ J
        vals, vecs = np.linalg.eigh(B)
        order = np.argsort(vals)[::-1][:2]
        vals = np.maximum(vals[order], 0)
        coords = vecs[:, order] * np.sqrt(vals)
        if coords.shape[1] < 2:
            coords = np.pad(coords, ((0, 0), (0, 2 - coords.shape[1])))
        return coords

    def _resolve_center(self, X, center, random_state):
        if center is None:
            return np.nanmean(X, axis=0)
        if isinstance(center, str) and center == "random":
            rng = np.random.default_rng(self.random_state if random_state is None else random_state)
            return X[int(rng.integers(0, len(X)))]
        if isinstance(center, (int, np.integer)):
            return X[int(center)]
        arr = np.asarray(center, dtype=float)
        if arr.shape[0] != X.shape[1]:
            warnings.warn("Explicit center dimensionality does not match; falling back to mean", RuntimeWarning)
            return np.nanmean(X, axis=0)
        return arr

    def _plot_colors(self, X, color_by):
        if color_by is None:
            return None, False
        if color_by not in X.columns:
            raise ValueError(f"color_by column {color_by!r} is not in X")
        series = X[color_by]
        return series, pd.api.types.is_numeric_dtype(series)

    def _as_dataframe(self, X):
        if isinstance(X, pd.DataFrame):
            return X
        return pd.DataFrame(X)

    def _to_2d(self, X, width: int | None = None):
        arr = X.toarray() if sparse.issparse(X) else np.asarray(X)
        if arr.ndim == 1:
            arr = arr.reshape(-1, 1)
        if width is not None:
            if arr.shape[1] < width:
                arr = np.pad(arr, ((0, 0), (0, width - arr.shape[1])))
            elif arr.shape[1] > width:
                arr = arr[:, :width]
        return arr

    def _residual(self, observed, prediction, task):
        if pd.isna(observed):
            return np.nan
        if task == "regression":
            return float(observed) - float(prediction)
        return np.nan

    def _discrepancy(self, observed, prediction, task):
        if pd.isna(observed):
            return np.nan
        if task == "regression":
            return abs(float(observed) - float(prediction))
        return float(observed != prediction)

    def _decoder_name(self):
        decoder = getattr(self, "decoder_", self.decoder)
        if decoder is None:
            return "MixedFeatureDecoder.random_forest"
        return decoder.__class__.__name__

    def _verbose_init(self):
        print("MIMIC init hyperparameters:")
        preview = self._verbose_configuration_preview()
        for key, value in preview.items():
            self._verbose_print_item(key, value)

    def _verbose_fit_configuration(self):
        if not self.verbose:
            return
        print("MIMIC resolved fit configuration:")
        print(f"  mode_: {self.mode_}")
        print(f"  level_: {self.level_}")
        print(f"  capacity_: {self.capacity_}")
        print(f"  bootstrap_: {self.bootstrap_}")
        print(f"  n_bootstrap_: {self.n_bootstrap_}")
        print(f"  generation_decode_mode_config_: {self.generation_decode_mode_config_}")
        self._verbose_print_item("encoder_", self.encoder_)
        self._verbose_print_item("decoder_", self.decoder_)
        self._verbose_print_item("policy_config_", self.policy_config_)

    def _verbose_fit_summary(self):
        if not self.verbose:
            return
        print("MIMIC fitted data sizes:")
        print(f"  input_rows: {len(self.train_X_)}")
        print(f"  input_columns: {len(self.columns_)}")
        print(f"  ignored_columns: {len(self.ignore_columns_)}")
        print(f"  regression_columns: {len(self.regression_columns_)}")
        print(f"  classification_columns: {len(self.classification_columns_)}")
        print(f"  model_columns: {len(self.model_columns_)}")
        print(f"  encoded_input_dim: {self.global_preprocessor_.output_dim_}")
        print(f"  train_embeddings_shape: {self.train_embeddings_.shape}")
        print(f"  resolved_generation_decode_mode: {self.generation_decode_mode_}")
        for column, sl in self.embedding_slices_.items():
            print(f"  embedding[{column}]: rows={self.train_embeddings_.shape[0]}, dim={sl.stop - sl.start}")

    @staticmethod
    def _verbose_value(value):
        if value is None or isinstance(value, (str, int, float, bool, tuple, list)):
            return value
        return value.__class__.__name__

    def _verbose_configuration_preview(self):
        params = dict(self.get_params(deep=False))
        try:
            mode_name = self._resolve_mode_name()
            capacity = self._validate_capacity(self.capacity)
            preset_params = self._capacity_parameters(capacity)
            _, _, preset_mode = self._preset_components(mode_name, preset_params)
            params["mode"] = mode_name
            params["capacity"] = capacity
            if self.generation_decode_mode == "auto" and mode_name is not None and self.decoder is None:
                params["generation_decode_mode"] = preset_mode
            else:
                params["generation_decode_mode"] = self.generation_decode_mode
        except ValueError:
            return params
        return params

    def _preset_components(self, mode_name, preset_params):
        if mode_name == "identity":
            return IdentityEncoder(), IdentityDecoder(), "direct"
        if mode_name == "direct":
            return self._capacity_resnet_encoder(preset_params), self._capacity_neural_decoder(preset_params), "direct"
        if mode_name == "factorised":
            return self._capacity_resnet_encoder(preset_params), self._capacity_neural_decoder(preset_params), "factorised"
        if mode_name == "joint":
            return self._capacity_resnet_encoder(preset_params), self._capacity_neural_decoder(preset_params), "joint"
        if mode_name == "energy_joint":
            return self._capacity_resnet_encoder(preset_params), self._capacity_neural_decoder(preset_params), "energy_joint"
        return (
            RandomForestPathEncoder(n_estimators=50, n_jobs=self.n_jobs),
            MixedFeatureDecoder.random_forest(
                n_estimators=50,
                random_state=self.random_state,
                n_jobs=self.n_jobs,
            ),
            "auto",
        )

    def _default_generation_policy(self):
        return GenerationPolicy(
            method="displacement",
            neighbour_mode="mutual",
            n_neighbors=5,
            lambda_range=(0.25, 0.75),
            categorical_displacement=True,
        )

    @classmethod
    def _verbose_print_item(cls, key, value, indent: int = 2):
        prefix = " " * indent
        if isinstance(value, dict):
            print(f"{prefix}{key}:")
            for child_key, child_value in value.items():
                cls._verbose_print_item(child_key, child_value, indent=indent + 2)
        elif cls._is_verbose_config_object(value):
            print(f"{prefix}{key}:")
            print(f"{prefix}  class: {value.__class__.__name__}")
            print(f"{prefix}  parameters:")
            for child_key, child_value in cls._verbose_object_parameters(value).items():
                cls._verbose_print_item(child_key, child_value, indent=indent + 4)
        elif isinstance(value, list):
            print(f"{prefix}{key}:")
            if not value:
                print(f"{prefix}  []")
            for item in value:
                print(f"{prefix}  - {cls._verbose_value(item)}")
        else:
            print(f"{prefix}{key}: {cls._verbose_value(value)}")

    @staticmethod
    def _is_verbose_config_object(value):
        return value is not None and (hasattr(value, "get_params") or is_dataclass(value))

    @staticmethod
    def _verbose_object_parameters(value):
        if hasattr(value, "get_params"):
            return dict(value.get_params(deep=False))
        if is_dataclass(value):
            return {field.name: getattr(value, field.name) for field in fields(value)}
        return {}


def mimic_data(
    df: pd.DataFrame,
    n_samples: int | None = None,
    *,
    mode="factorised",
    capacity: float = 0.25,
    save_model=None,
    load_model=None,
    refit: bool = False,
    privacy_filter=None,
    n_iterations: int = 1,
    include_original: bool = False,
    return_identifiability: bool = False,
    exclude_ancestor_top_k: int | None = None,
    ancestor_max_retries: int = 32,
    min_distance_k: int | None = None,
    min_neighbor_distance: float | None = None,
    distance_numeric_weight: float = 0.5,
    **mimic_kwargs,
) -> pd.DataFrame | tuple[pd.DataFrame, pd.DataFrame]:
    """Fit a default MIMIC model and return synthetic rows for ``df``.

    This is the smallest public interface for one-shot generation. By default
    it returns the same number of rows as the input dataframe. Additional
    keyword arguments are passed to ``MIMIC`` for callers who need to override
    defaults such as ``random_state`` or ``columns``. Pass ``save_model`` to
    persist a freshly fitted model, or ``load_model`` to sample from a fitted
    local artifact without retraining. Use ``refit=True`` to fit a fresh model
    even when ``load_model`` is supplied. Iteration, reporting, and
    ``exclude_ancestor_top_k`` options are forwarded to :meth:`MIMIC.sample`.
    """

    if load_model is not None and not refit:
        model = MIMIC.load(load_model)
    else:
        model = MIMIC(mode=mode, capacity=capacity, **mimic_kwargs)
        model.fit(df)
        if save_model is not None:
            model.save(save_model)
    return model.sample(
        len(df) if n_samples is None else n_samples,
        privacy_filter=privacy_filter,
        n_iterations=n_iterations,
        include_original=include_original,
        return_identifiability=return_identifiability,
        exclude_ancestor_top_k=exclude_ancestor_top_k,
        ancestor_max_retries=ancestor_max_retries,
        min_distance_k=min_distance_k,
        min_neighbor_distance=min_neighbor_distance,
        distance_numeric_weight=distance_numeric_weight,
    )


sample = mimic_data
sample_dataframe = mimic_data
