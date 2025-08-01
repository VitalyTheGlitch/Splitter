import numpy as np
import matplotlib.pyplot as plt
import os
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from .base_classifier import BaseClassifier

class KMeansClassifier(BaseClassifier):
    def __init__(self, n_instruments=None, random_state=42):
        super().__init__(n_instruments)

        self.random_state = random_state
        self.kmeans = None
        self.scaler = StandardScaler()
        self.instrument_mapping = {}
    
    def fit(self, features):
        if self.n_instruments is None:
            self.n_instruments = self._estimate_optimal_clusters(features)
        
        features_scaled = self.scaler.fit_transform(features)
        
        self.kmeans = KMeans(n_clusters=self.n_instruments, random_state=self.random_state)
        self.kmeans.fit(features_scaled)
        
        self._determine_instrument_mapping(features, self.kmeans.labels_)
        
        self.is_fitted = True
    
    def predict(self, features):
        if not self.is_fitted:
            raise ValueError('Классификатор не обучен')
        
        features_scaled = self.scaler.transform(features)
        
        return self.kmeans.predict(features_scaled)
    
    def get_instrument_mapping(self):
        if not self.is_fitted:
            raise ValueError('Классификатор не обучен')
        
        return self.instrument_mapping
    
    def _estimate_optimal_clusters(self, features):
        features_scaled = self.scaler.fit_transform(features)
        
        max_clusters = min(10, features.shape[0] // 5)
        max_clusters = max(2, max_clusters)
        
        inertias = []

        for k in range(1, max_clusters + 1):
            kmeans = KMeans(n_clusters=k, random_state=self.random_state)
            kmeans.fit(features_scaled)
            inertias.append(kmeans.inertia_)
        
        optimal_k = 2
        
        if len(inertias) > 2:
            inertia_changes = [inertias[i-1] - inertias[i] for i in range(1, len(inertias))]
            normalized_changes = [change / inertias[0] for change in inertia_changes]
            
            for i in range(len(normalized_changes) - 1):
                if normalized_changes[i] - normalized_changes[i+1] < 0.1:
                    optimal_k = i + 2

                    break
        
        return optimal_k
    
    def _determine_instrument_mapping(self, features, labels):
        cluster_features = {}
        
        for i in range(self.n_instruments):
            cluster_mask = (labels == i)
            cluster_data = features[cluster_mask]
            
            if len(cluster_data) > 0:
                cluster_features[i] = {
                    'mean': np.mean(cluster_data, axis=0),
                    'std': np.std(cluster_data, axis=0),
                    'count': len(cluster_data)
                }
        
        if features.shape[1] > 0:
            clusters_by_pitch = sorted(cluster_features.keys(), 
                                      key=lambda x: cluster_features[x]['mean'][0])
            
            instrument_names = self._get_default_instrument_names(self.n_instruments)
            
            for i, cluster in enumerate(clusters_by_pitch):
                if i < len(instrument_names):
                    self.instrument_mapping[cluster] = instrument_names[i]
                
                else:
                    self.instrument_mapping[cluster] = f'instrument_{cluster}'
        else:
            for i in range(self.n_instruments):
                self.instrument_mapping[i] = f'instrument_{i}'
    
    def _get_default_instrument_names(self, n_instruments):
        if n_instruments == 2:
            return ['piano', 'violin']

        elif n_instruments == 3:
            return ['piano', 'violin', 'cello']

        elif n_instruments == 4:
            return ['piano', 'violin', 'cello', 'flute']

        default_names = ['piano', 'violin', 'cello', 'flute', 'trumpet', 
                        'guitar', 'bass', 'drums', 'organ', 'choir']

        return default_names[:n_instruments]
    
    def visualize_clusters(self, features, labels, feature_names, output_dir):
        if not os.path.exists(output_dir):
            os.makedirs(output_dir)
        
        instrument_mapping = self.get_instrument_mapping()
        
        plt.figure(figsize=(12, 6))

        for cluster in range(self.n_instruments):
            cluster_mask = (labels == cluster)

            if np.any(cluster_mask):
                cluster_pitches = features[cluster_mask, 0]
                plt.hist(cluster_pitches, bins=30, alpha=0.5, 
                        label=f'{instrument_mapping.get(cluster, f'Cluster {cluster}')}')
        
        plt.xlabel('MIDI Pitch')
        plt.ylabel('Count')
        plt.title('Распределение высот по кластерам')
        plt.legend()
        plt.grid(True)
        plt.savefig(os.path.join(output_dir, 'cluster_pitch_distribution.png'))
        plt.close()
        
        if features.shape[1] >= 2:
            plt.figure(figsize=(12, 8))

            for cluster in range(self.n_instruments):
                cluster_mask = (labels == cluster)

                if np.any(cluster_mask):
                    plt.scatter(features[cluster_mask, 0], features[cluster_mask, 1], alpha=0.7,
                              label=f'{instrument_mapping.get(cluster, f'Cluster {cluster}')}')
            
            plt.xlabel(feature_names[0] if len(feature_names) > 0 else 'Feature 0')
            plt.ylabel(feature_names[1] if len(feature_names) > 1 else 'Feature 1')
            plt.title('Кластеризация нот')
            plt.legend()
            plt.grid(True)
            plt.savefig(os.path.join(output_dir, 'note_clusters.png'))
            plt.close()
        
        if self.kmeans is not None:
            centers = self.scaler.inverse_transform(self.kmeans.cluster_centers_)
            
            plt.figure(figsize=(12, 8))

            for i, center in enumerate(centers):
                plt.scatter(center[0], center[1], s=200, alpha=0.8, marker='X',
                          label=f'{instrument_mapping.get(i, f'Cluster {i}')} Center')
                
            plt.xlabel(feature_names[0] if len(feature_names) > 0 else 'Feature 0')
            plt.ylabel(feature_names[1] if len(feature_names) > 1 else 'Feature 1')
            plt.title('Центроиды кластеров')
            plt.legend()
            plt.grid(True)
            plt.savefig(os.path.join(output_dir, 'cluster_centers.png'))
            plt.close()
