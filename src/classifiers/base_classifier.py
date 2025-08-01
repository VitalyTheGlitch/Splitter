import numpy as np
from abc import ABC, abstractmethod

class BaseClassifier(ABC):
    def __init__(self, n_instruments=None):
        self.n_instruments = n_instruments
        self.is_fitted = False
    
    @abstractmethod
    def fit(self, features):
        pass
    
    @abstractmethod
    def predict(self, features):
        pass
    
    def fit_predict(self, features):
        self.fit(features)

        return self.predict(features)
    
    @abstractmethod
    def get_instrument_mapping(self):
        pass
    
    def assign_labels_to_notes(self, notes, labels):
        if len(notes) != len(labels):
            raise ValueError('Количество нот и меток должно совпадать')
        
        instrument_mapping = self.get_instrument_mapping()
        
        for i, note in enumerate(notes):
            note['instrument_label'] = int(labels[i])
            note['instrument_name'] = instrument_mapping.get(int(labels[i]), f'instrument_{labels[i]}')
        
        return notes
    
    def group_notes_by_instrument(self, notes):
        if not all('instrument_label' in note for note in notes):
            raise ValueError('Не все ноты имеют метку инструмента')
        
        notes_by_instrument = {}

        for note in notes:
            label = note['instrument_label']

            if label not in notes_by_instrument:
                notes_by_instrument[label] = []

            notes_by_instrument[label].append(note)
        
        return notes_by_instrument
