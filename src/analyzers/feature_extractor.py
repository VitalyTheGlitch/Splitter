import numpy as np
import os
import matplotlib.pyplot as plt
from ..core.midi_handler import MIDIHandler
from ..core.audio_handler import AudioHandler

class FeatureExtractor:
    def __init__(self, midi_handler=None, audio_handler=None):
        self.midi_handler = midi_handler
        self.audio_handler = audio_handler
    
    def extract_midi_features(self):
        if not self.midi_handler:
            raise ValueError('MIDI обработчик не инициализирован')
        
        notes = self.midi_handler.extract_notes()
        
        for note in notes:
            note['normalized_pitch'] = note['pitch'] / 127.0
            note['normalized_velocity'] = note['velocity'] / 127.0
            note['log_duration'] = np.log1p(note['duration'])
        
        return notes
    
    def extract_combined_features(self, output_dir=None):
        if not self.midi_handler:
            raise ValueError('MIDI обработчик не инициализирован')
        
        midi_notes = self.extract_midi_features()
        
        if self.audio_handler:
            note_times = [(note['start'], note['end']) for note in midi_notes]
            audio_features = self.audio_handler.extract_note_level_features(note_times)
            
            if len(audio_features) == len(midi_notes):
                for i, (note, audio_feature) in enumerate(zip(midi_notes, audio_features)):
                    midi_notes[i].update(audio_feature)

            else:
                for note in midi_notes:
                    start_time = note['start']
                    closest_feature = min(audio_features, 
                                         key=lambda x: abs(x['start_time'] - start_time),
                                         default=None)
                    
                    if closest_feature:
                        if abs(closest_feature['start_time'] - start_time) < 0.1:
                            note.update(closest_feature)
        
        if output_dir and len(midi_notes) > 0:
            self._visualize_features(midi_notes, output_dir)
        
        return midi_notes
    
    def _visualize_features(self, notes, output_dir):
        if not os.path.exists(output_dir):
            os.makedirs(output_dir)
        
        pitches = [note['pitch'] for note in notes if 'pitch' in note]
        velocities = [note['velocity'] for note in notes if 'velocity' in note]
        durations = [note['duration'] for note in notes if 'duration' in note]
        
        plt.figure(figsize=(12, 6))
        plt.hist(pitches, bins=127, range=(0, 127))
        plt.xlabel('MIDI Pitch')
        plt.ylabel('Count')
        plt.title('Распределение нот по высоте')
        plt.grid(True)
        plt.savefig(os.path.join(output_dir, 'pitch_distribution.png'))
        plt.close()
        
        plt.figure(figsize=(12, 6))
        plt.hist(velocities, bins=20)
        plt.xlabel('Velocity')
        plt.ylabel('Count')
        plt.title('Распределение нот по громкости')
        plt.grid(True)
        plt.savefig(os.path.join(output_dir, 'velocity_distribution.png'))
        plt.close()
        
        plt.figure(figsize=(12, 6))
        plt.hist(durations, bins=20)
        plt.xlabel('Duration (seconds)')
        plt.ylabel('Count')
        plt.title('Распределение нот по длительности')
        plt.grid(True)
        plt.savefig(os.path.join(output_dir, 'duration_distribution.png'))
        plt.close()
        
        if 'centroid' in notes[0]:
            centroids = [note['centroid'] for note in notes if 'centroid' in note]
            
            plt.figure(figsize=(12, 6))
            plt.scatter(pitches, centroids, alpha=0.7)
            plt.xlabel('MIDI Pitch')
            plt.ylabel('Spectral Centroid')
            plt.title('Спектральный центроид относительно высоты нот')
            plt.grid(True)
            plt.savefig(os.path.join(output_dir, 'pitch_vs_centroid.png'))
            plt.close()
        
        plt.figure(figsize=(15, 8))
        for note in notes:
            if 'start' in note and 'end' in note and 'pitch' in note:
                plt.plot([note['start'], note['end']], [note['pitch'], note['pitch']], 'b-', linewidth=1)
        plt.xlabel('Time (seconds)')
        plt.ylabel('MIDI Pitch')
        plt.title('Piano Roll Representation')
        plt.grid(True)
        plt.savefig(os.path.join(output_dir, 'piano_roll.png'))
        plt.close()
    
    def prepare_features_for_clustering(self, notes):
        available_features = []
        
        if 'pitch' in notes[0]:
            available_features.append('pitch')
        
        if 'velocity' in notes[0]:
            available_features.append('velocity')

        if 'duration' in notes[0]:
            available_features.append('duration')
        
        if 'centroid' in notes[0]:
            available_features.append('centroid')
        if 'contrast' in notes[0]:
            available_features.append('contrast')
        if 'rolloff' in notes[0]:
            available_features.append('rolloff')
        if 'rms' in notes[0]:
            available_features.append('rms')
        
        features = []
        for note in notes:
            note_features = []
            for feature in available_features:
                if feature in note:
                    note_features.append(note[feature])
                else:
                    note_features.append(0)
            features.append(note_features)
        
        return np.array(features)
