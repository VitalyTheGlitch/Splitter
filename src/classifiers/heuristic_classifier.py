import numpy as np
import matplotlib.pyplot as plt
import os
from .base_classifier import BaseClassifier

class HeuristicClassifier(BaseClassifier):
    def __init__(self, n_instruments=None, rules=None):
        super().__init__(n_instruments)

        self.rules = rules if rules is not None else self._get_default_rules()
        self.instrument_mapping = {}
        self.feature_indices = {}
    
    def fit(self, features):
        if self.n_instruments is None:
            self.n_instruments = 2
        
        for i in range(self.n_instruments):
            self.instrument_mapping[i] = self._get_instrument_name(i)
        
        self.is_fitted = True
    
    def predict(self, features):
        if not self.is_fitted:
            raise ValueError('Классификатор не обучен')
        
        labels = np.zeros(features.shape[0], dtype=int)
        
        for i, feature_vector in enumerate(features):
            instrument = self._apply_rules(feature_vector)
            labels[i] = instrument
        
        if self.rules.get('use_context', True) and features.shape[0] > 2:
            labels = self._apply_context_rules(features, labels)
        
        return labels
    
    def get_instrument_mapping(self):
        if not self.is_fitted:
            raise ValueError('Классификатор не обучен')
        
        return self.instrument_mapping
    
    def _get_default_rules(self):
        return {
            'pitch_rules': [
                {'min': 0, 'max': 45, 'instrument': 0},
                {'min': 75, 'max': 127, 'instrument': 1}
            ],
            'spectral_rules': [
                {'feature': 'centroid', 'threshold': 1500, 'comparison': '>', 'instrument': 1},
                {'feature': 'rolloff', 'threshold': 5000, 'comparison': '>', 'instrument': 1}
            ],
            'duration_rules': [
                {'min': 0, 'max': 0.1, 'instrument': 0},
                {'min': 2.0, 'max': float('inf'), 'instrument': 1}
            ],
            'velocity_rules': [
                {'min': 0, 'max': 60, 'instrument': 1},
                {'min': 100, 'max': 127, 'instrument': 0}
            ],
            'use_context': True,
            'context_window': 3,
            'context_threshold': 0.7
        }
    
    def _apply_rules(self, feature_vector):
        votes = np.zeros(self.n_instruments)
        pitch = feature_vector[0]

        for rule in self.rules.get('pitch_rules', []):
            if rule['min'] <= pitch <= rule['max']:
                votes[rule['instrument']] += 1
        
        if len(feature_vector) > 2:
            duration = feature_vector[2]

            for rule in self.rules.get('duration_rules', []):
                if rule['min'] <= duration <= rule['max']:
                    votes[rule['instrument']] += 1
        
        if len(feature_vector) > 1:
            velocity = feature_vector[1]

            for rule in self.rules.get('velocity_rules', []):
                if rule['min'] <= velocity <= rule['max']:
                    votes[rule['instrument']] += 0.5
        
        for rule in self.rules.get('spectral_rules', []):
            feature_name = rule['feature']
            feature_idx = self.feature_indices.get(feature_name)
            
            if feature_idx is not None and feature_idx < len(feature_vector):
                feature_value = feature_vector[feature_idx]
                threshold = rule['threshold']
                comparison = rule['comparison']
                
                if (comparison == '>' and feature_value > threshold) or \
                   (comparison == '<' and feature_value < threshold) or \
                   (comparison == '>=' and feature_value >= threshold) or \
                   (comparison == '<=' and feature_value <= threshold) or \
                   (comparison == '==' and feature_value == threshold):
                    votes[rule['instrument']] += 1.5
        
        if np.sum(votes) > 0:
            return np.argmax(votes)

        return 0 if pitch < 60 else 1
    
    def _apply_context_rules(self, features, labels):
        window_size = self.rules.get('context_window', 3)
        threshold = self.rules.get('context_threshold', 0.7)
        
        new_labels = labels.copy()
        
        for i in range(len(labels)):
            start = max(0, i - window_size)
            end = min(len(labels), i + window_size + 1)
            
            window_labels = labels[start:end]
            
            if len(window_labels) > 0:
                unique_labels, counts = np.unique(window_labels, return_counts=True)
                max_count = np.max(counts)
                max_label = unique_labels[np.argmax(counts)]
                
                if max_count / len(window_labels) >= threshold:
                    if labels[i] != max_label:
                        if i > 0 and i < len(features) - 1:
                            if len(features[i]) > 3 and len(features[i-1]) > 3:
                                time_diff = abs(features[i][3] - features[i-1][3])
                                
                                if time_diff < 0.2:
                                    new_labels[i] = max_label
        
        return new_labels
    
    def _get_instrument_name(self, instrument_idx):
        instrument_names = ['piano', 'violin', 'cello', 'flute', 'trumpet', 
                           'guitar', 'bass', 'drums', 'organ', 'choir']
        
        if instrument_idx < len(instrument_names):
            return instrument_names[instrument_idx]
        
        return f'instrument_{instrument_idx}'
    
    def set_feature_indices(self, feature_names):
        self.feature_indices = {name: i for i, name in enumerate(feature_names)}
    
    def visualize_rules(self, features, labels, feature_names, output_dir):
        if not os.path.exists(output_dir):
            os.makedirs(output_dir)
        
        instrument_mapping = self.get_instrument_mapping()
        
        plt.figure(figsize=(12, 6))

        for instrument in range(self.n_instruments):
            instrument_mask = (labels == instrument)

            if np.any(instrument_mask):
                instrument_pitches = features[instrument_mask, 0]

                plt.hist(instrument_pitches, bins=30, alpha=0.5, 
                        label=f'{instrument_mapping.get(instrument, f'Instrument {instrument}')}')
        
        plt.xlabel('MIDI Pitch')
        plt.ylabel('Count')
        plt.title('Распределение высот по инструментам')
        plt.legend()
        plt.grid(True)
        plt.savefig(os.path.join(output_dir, 'heuristic_pitch_distribution.png'))
        plt.close()
        
        plt.figure(figsize=(12, 6))

        for rule in self.rules.get('pitch_rules', []):
            plt.axvspan(rule['min'], rule['max'], alpha=0.2, 
                       color=f'C{rule['instrument']}', 
                       label=f'{instrument_mapping.get(rule['instrument'], f'Instrument {rule['instrument']}')} Rule')
        
        for instrument in range(self.n_instruments):
            instrument_mask = (labels == instrument)

            if np.any(instrument_mask):
                instrument_pitches = features[instrument_mask, 0]
                plt.hist(instrument_pitches, bins=30, alpha=0.5, 
                        label=f'{instrument_mapping.get(instrument, f'Instrument {instrument}')}')
        
        plt.xlabel('MIDI Pitch')
        plt.ylabel('Count')
        plt.title('Правила для высоты нот')
        plt.legend()
        plt.grid(True)
        plt.savefig(os.path.join(output_dir, 'pitch_rules.png'))
        plt.close()
        
        if features.shape[1] >= 2:
            plt.figure(figsize=(12, 8))

            for instrument in range(self.n_instruments):
                instrument_mask = (labels == instrument)

                if np.any(instrument_mask):
                    plt.scatter(features[instrument_mask, 0], features[instrument_mask, 1], alpha=0.7,
                              label=f'{instrument_mapping.get(instrument, f'Instrument {instrument}')}')
            
            plt.xlabel(feature_names[0] if len(feature_names) > 0 else 'Feature 0')
            plt.ylabel(feature_names[1] if len(feature_names) > 1 else 'Feature 1')
            plt.title('Распределение нот по инструментам')
            plt.legend()
            plt.grid(True)
            plt.savefig(os.path.join(output_dir, 'heuristic_note_distribution.png'))
            plt.close()
