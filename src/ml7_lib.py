import time
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.base import ClusterMixin, TransformerMixin, BaseEstimator
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import silhouette_score, r2_score, mean_absolute_error
from collections import deque

FEATURES_TO_KEEP = [
    'Elevator', 'HardwoodFloors', 'CatsAllowed', 'DogsAllowed', 'Doorman',
    'Dishwasher', 'NoFee', 'LaundryinBuilding', 'FitnessCenter', 'Pre-War',
    'LaundryinUnit', 'RoofDeck', 'OutdoorSpace', 'DiningRoom',
    'HighSpeedInternet', 'Balcony', 'SwimmingPool', 'LaundryInBuilding',
    'NewConstruction', 'Terrace',
]

FEATERES_TO_DROP = ['features', 'created', 'description', 'display_address', 'building_id', 'listing_id', 'photos', 'manager_id', 'street_address']

FEATURES_TO_KEEP = [f.lower().replace('-', '').replace(' ', '') for f in FEATURES_TO_KEEP]

INTEREST_MAP = {'low': 0, 'medium': 1, 'high': 2}

NY_LATITUDE = np.deg2rad(40.7128)
NY_LONGITUDE = np.deg2rad(-74.0060)

def benchmark_model(pipeline, X_train_raw, y_train, X_test_raw, y_test, model):
    pipeline.set_params(lasso=model)
    t0 = time.time()
    pipeline.fit(X_train_raw.copy(), y_train)
    elapsed = time.time() - t0
    y_pred = pipeline.predict(X_test_raw)
    return elapsed, r2_score(y_test, y_pred), mean_absolute_error(y_test, y_pred)


def plot_geo_clusters(X, labels, title, labels_ref=None, title_ref=None):
    n = 1 if labels_ref is None else 2
    fig, axes = plt.subplots(1, n, figsize=(8 * n, 7))
    if n == 1:
        axes = [axes]
    sns.scatterplot(data=X, x="longitude", y="latitude", hue=labels, palette="tab10", s=5, alpha=0.5, ax=axes[0])
    axes[0].set_title(title)
    axes[0].legend(title="cluster", markerscale=3)
    if labels_ref is not None:
        sns.scatterplot(data=X, x="longitude", y="latitude", hue=labels_ref, palette="tab10", s=5, alpha=0.5, ax=axes[1])
        axes[1].set_title(title_ref)
        axes[1].legend(title="cluster", markerscale=3)
    plt.tight_layout()
    plt.show()

def plot_feature_importance(coefs, title="Lasso Feature Importance"):
    plt.figure(figsize=(10, 8))
    plt.barh(coefs["feature"], coefs["coef"])
    plt.xlabel("|coefficient|")
    plt.title(title)
    plt.show()

def benchmark_clusterer(pipeline, X_train_raw, y_train, X_scaled, clusterer, cols):
    pipeline.set_params(cluster=ClusterFeatureAdder(clusterer, cols=cols, col_name="cluster"))
    t0 = time.time()
    pipeline.fit(X_train_raw.copy(), y_train)
    elapsed = time.time() - t0

    if hasattr(clusterer, 'labels_'):
        labels = clusterer.labels_
    else:
        labels = clusterer.predict(X_scaled[cols])

    valid = labels >= 0
    if valid.sum() > 1 and len(np.unique(labels[valid])) > 1:
        score = silhouette_score(X_scaled[cols][valid], labels[valid])
    else:
        score = np.nan

    return elapsed, score, labels


def plot_pairwise(X, labels, cols, title):
    pairs = [(cols[0], cols[1]), (cols[0], cols[2]), (cols[1], cols[2])]
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    for ax, (xc, yc) in zip(axes, pairs):
        sns.scatterplot(data=X, x=xc, y=yc, hue=labels, palette="tab10", s=10, alpha=0.5, ax=ax, legend=False)
        ax.set_title(f"{xc} vs {yc}")
    handles, lbls = axes[0].get_legend_handles_labels()
    fig.legend(handles, lbls, title="cluster", markerscale=3, bbox_to_anchor=(1.01, 0.5), loc="center left")
    fig.suptitle(title)
    plt.tight_layout()
    plt.show()


class TrainFilterPipeline:
    def __init__(self, max_distance: float = 30,
                 lower_q: float = 0.01, upper_q: float = 0.99,
                 max_bedrooms: int = 5, max_bathrooms: int = 4,
                 target_col: str = "price"):
        self.max_distance = max_distance
        self.lower_q = lower_q
        self.upper_q = upper_q
        self.max_bedrooms = max_bedrooms
        self.max_bathrooms = max_bathrooms
        self.target_col = target_col

    def fit_transform(self, df):
        lower = df["price"].quantile(self.lower_q)
        upper = df["price"].quantile(self.upper_q)
        mask = (
            df["price"].between(lower, upper) &
            (df["bedrooms"] < self.max_bedrooms) &
            (df["bathrooms"] < self.max_bathrooms)
        )
        df = df.loc[mask].reset_index(drop=True)

        dist = df.apply(
            lambda row: FeatureTransform._FeatureTransform__distance_to_ny(
                row["latitude"], row["longitude"]
            ), axis=1
        )
        df = df[dist <= self.max_distance].reset_index(drop=True)

        y = df[self.target_col].reset_index(drop=True)
        X = df.drop(columns=[self.target_col])
        return X, y

class FeatureTransform(BaseEstimator, TransformerMixin):
    def __init__(self, max_distance: float = None):
        self.max_distance = max_distance

    def fit(self, X, y=None):
        return self

    @staticmethod
    def __distance_to_ny(latitude, longitude):
        lat_rad = np.deg2rad(latitude)
        lon_rad = np.deg2rad(longitude)

        arg = np.sin(lat_rad) * np.sin(NY_LATITUDE) + np.cos(lat_rad) * np.cos(NY_LATITUDE) * np.cos(NY_LONGITUDE - lon_rad)
        return np.arccos(np.clip(arg, -1.0, 1.0)) * 6371

    def transform(self, X):
        X = X.copy()
        for feature in FEATURES_TO_KEEP:
            X[feature] = X["features"].apply(
                lambda lst, f=feature: int(any(f in x.lower() for x in lst))
            )
        if "interest_level" in X.columns:
            X["interest_level"] = X["interest_level"].map(INTEREST_MAP)

        X["distance_to_ny"] = X.apply(
            lambda row: FeatureTransform._FeatureTransform__distance_to_ny(row["latitude"], row["longitude"]),
            axis=1
        )

        if self.max_distance is not None:
            X = X[X["distance_to_ny"] <= self.max_distance].reset_index(drop=True)

        X = X.drop(columns=FEATERES_TO_DROP, errors='ignore')
        return X

class ClusterFeatureAdder(BaseEstimator, TransformerMixin):
    """Adds cluster labels as a new column after scaling.
    normalize=True maps cluster IDs to [0,1] so they match MinMaxScaled features."""
    def __init__(self, clusterer, cols=None, col_name="cluster", normalize=True, drop_cols=True):
        self.clusterer = clusterer
        self.cols = cols
        self.col_name = col_name
        self.normalize = normalize
        self.drop_cols = drop_cols

    def _get_data(self, X):
        if self.cols is not None:
            return X[self.cols].values if isinstance(X, pd.DataFrame) else X
        return X.values if isinstance(X, pd.DataFrame) else X

    def fit(self, X, y=None):
        data = self._get_data(X)
        self.clusterer.fit(data)
        if not hasattr(self.clusterer, 'predict'):
            self._train_data = data
            self._train_labels = self.clusterer.labels_.copy()
        labels = self.clusterer.labels_ if hasattr(self.clusterer, 'labels_') else self.clusterer.predict(data)
        valid = labels[labels >= 0]
        self._max_label = valid.max() if len(valid) > 0 else 1
        return self

    def transform(self, X):
        X = X.copy()
        data = self._get_data(X)
        if hasattr(self.clusterer, 'predict'):
            labels = self.clusterer.predict(data)
        else:
            dists = np.linalg.norm(data[:, np.newaxis] - self._train_data[np.newaxis, :], axis=2)
            labels = self._train_labels[np.argmin(dists, axis=1)]
        X[self.col_name] = labels.astype(float)
        if self.normalize and self._max_label > 0:
            X[self.col_name] = X[self.col_name] / self._max_label
        if self.drop_cols and self.cols is not None:
            X = X.drop(columns=self.cols, errors='ignore')
        return X

class KMeans(BaseEstimator, ClusterMixin):
    def __init__(self, n_clusters=8, max_iter=300, tol=1e-4, random_state=None):
        self.n_clusters = n_clusters
        self.max_iter = max_iter
        self.tol = tol
        self.random_state = random_state
        self.labels_ = []

    def __init_centroids(self, X):
        if isinstance(X, pd.DataFrame):
            X_vals = X.values
        else:
            X_vals = X
        n_samples = X_vals.shape[0]
        choice_idxs = np.random.choice(n_samples, size=self.n_clusters, replace=False)
        return X_vals[choice_idxs]

    def fit(self, X):
        if self.random_state is not None: np.random.seed(self.random_state)
        self.centroids_ = self.__init_centroids(X)
        if isinstance(X, pd.DataFrame): X_vals = X.values
        else: X_vals = X
        for i in range(self.max_iter):
            dists = np.linalg.norm(
                X_vals[:, np.newaxis, :] - self.centroids_[np.newaxis, :, :], 
                axis=2
            )

            labels = np.argmin(dists, axis=1)
            new_centroids = np.empty_like(self.centroids_)
            for j in range(self.n_clusters):
                mask = (labels == j)
                if any(mask):
                    new_centroids[j] = X_vals[mask].mean(axis=0)
                else: new_centroids[j] = X_vals[np.random.choice(len(X_vals), size=1)]

            shift = np.linalg.norm(new_centroids - self.centroids_, axis=1).max()
            self.centroids_ = new_centroids
            if shift < self.tol:
                break
        assigned_dists = dists[np.arange(len(labels)), labels]
        self.inertia_ = np.sum(assigned_dists ** 2)
        self.labels_ = labels
        return self

    def predict(self, X):
        if isinstance(X, pd.DataFrame): X_vals = X.values
        else: X_vals = X

        dists = np.linalg.norm(
            X_vals[:, np.newaxis, :] - self.centroids_[np.newaxis, :, :],
            axis=2
        )
        labels = np.argmin(dists, axis=1)
        return labels
    
class DBSCAN(BaseEstimator, ClusterMixin):
    def __init__(self, eps=0.5, min_samples=5):
        self.eps = eps
        self.min_samples = min_samples

    def __get_neighbors(self, X_vals, point_idx):
        dists = np.linalg.norm(X_vals - X_vals[point_idx], axis=1)
        return np.where(dists <= self.eps)[0]
     
    def __expand_cluster(self, X, labels, neighbors, cluster_id):
        queue = deque(neighbors)
        queued = set(neighbors)
        while queue:
            idx = queue.popleft()
            if labels[idx] == -1: labels[idx] = cluster_id
            if labels[idx] != -2: continue
            labels[idx] = cluster_id
            new_neighbors = self.__get_neighbors(X, idx)
            if len(new_neighbors) >= self.min_samples:
                for n in new_neighbors:
                    if n not in queued:
                        queued.add(n)
                        queue.append(n)

    def fit(self, X):
        
        if isinstance(X, pd.DataFrame):
            X_vals = X.values
        else: X_vals = X

        n = len(X_vals)
        labels = np.full(n, -2)
        cluster_id = 0

        for i in range(n):
            if labels[i] != -2: continue

            neighbors = self.__get_neighbors(X_vals, i)
            if len(neighbors) < self.min_samples:
                labels[i] = -1

            else: 
                labels[i] = cluster_id
                self.__expand_cluster(X_vals, labels, neighbors, cluster_id)
                cluster_id += 1
        self.X_train_ = X_vals
        self.labels_ = labels
        return self
    
    def predict(self, X):
        if isinstance(X, pd.DataFrame):
            X_vals = X.values
        else: X_vals = X
        result = np.empty(len(X_vals), dtype=int)
        for i, point in enumerate(X_vals):
            dists = np.linalg.norm(self.X_train_ - point, axis=1)
            result[i] = self.labels_[np.argmin(dists)]
        
        return result