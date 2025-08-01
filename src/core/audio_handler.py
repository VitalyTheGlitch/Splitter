import librosa
import numpy as np
import matplotlib.pyplot as plt
import os

class AudioHandler:
    def __init__(self, audio_path=None):
        self.audio_path = audio_path
        self.y = None
        self.sr = None
        
        if audio_path:
            self.load_audio(audio_path)
    
    def load_audio(self, audio_path):
        self.audio_path = audio_path

        try:
            self.y, self.sr = librosa.load(audio_path, sr=None)
        except Exception as e:
            raise ValueError(f'Ошибка при загрузке аудио файла: {e}')
    
    def get_basic_info(self):
        if self.y is None or self.sr is None:
            raise ValueError('Аудио файл не загружен')
        
        duration = librosa.get_duration(y=self.y, sr=self.sr)
        
        try:
            tempo, _ = librosa.beat.beat_track(y=self.y, sr=self.sr)
        except:
            tempo = None
        
        rms = librosa.feature.rms(y=self.y)[0]
        
        info = {
            'duration': duration,
            'sample_rate': self.sr,
            'samples_count': len(self.y),
            'estimated_tempo': tempo,
            'mean_rms': float(np.mean(rms)),
            'max_rms': float(np.max(rms))
        }
        
        return info
    
    def extract_features(self):
        if self.y is None or self.sr is None:
            raise ValueError('Аудио файл не загружен')
        
        chroma = librosa.feature.chroma_cqt(y=self.y, sr=self.sr)
        spectral_centroid = librosa.feature.spectral_centroid(y=self.y, sr=self.sr)
        mfcc = librosa.feature.mfcc(y=self.y, sr=self.sr, n_mfcc=13)
        onset_env = librosa.onset.onset_strength(y=self.y, sr=self.sr)
        onset_frames = librosa.onset.onset_detect(onset_envelope=onset_env, sr=self.sr)
        onset_times = librosa.frames_to_time(onset_frames, sr=self.sr)
        stft = librosa.stft(self.y)
        spectrogram = np.abs(stft)
        
        features = {
            'chroma': chroma,
            'spectral_centroid': spectral_centroid,
            'mfcc': mfcc,
            'onset_env': onset_env,
            'onset_times': onset_times,
            'spectrogram': spectrogram,
            'y': self.y,
            'sr': self.sr
        }
        
        return features
    
    def extract_note_level_features(self, note_times):
        if self.y is None or self.sr is None:
            raise ValueError('Аудио файл не загружен')
        
        note_features = []
        
        for start_time, end_time in note_times:
            start_sample = int(start_time * self.sr)
            end_sample = int(end_time * self.sr)
            
            if end_sample > len(self.y):
                end_sample = len(self.y)
            
            if start_sample >= end_sample or start_sample < 0:
                continue
            
            note_audio = self.y[start_sample:end_sample]
            
            if len(note_audio) == 0:
                continue
            
            try:
                centroid = librosa.feature.spectral_centroid(y=note_audio, sr=self.sr).mean()
                contrast = librosa.feature.spectral_contrast(y=note_audio, sr=self.sr).mean()
                rolloff = librosa.feature.spectral_rolloff(y=note_audio, sr=self.sr).mean()
                mfcc = librosa.feature.mfcc(y=note_audio, sr=self.sr, n_mfcc=13).mean(axis=1)
                rms = librosa.feature.rms(y=note_audio).mean()
                
                note_feature = {
                    'start_time': start_time,
                    'end_time': end_time,
                    'duration': end_time - start_time,
                    'centroid': float(centroid),
                    'contrast': float(contrast),
                    'rolloff': float(rolloff),
                    'mfcc': mfcc.tolist(),
                    'rms': float(rms)
                }
                
                note_features.append(note_feature)
            except Exception as e:
                continue
        
        return note_features
    
    def visualize_features(self, features, output_dir):
        if not os.path.exists(output_dir):
            os.makedirs(output_dir)
        
        visualizations = {}
        
        plt.figure(figsize=(15, 5))
        librosa.display.specshow(features['chroma'], y_axis='chroma', x_axis='time', sr=features['sr'])
        plt.colorbar()
        plt.title('Хроматограмма')
        plt.tight_layout()
        chroma_path = os.path.join(output_dir, 'chroma.png')
        plt.savefig(chroma_path)
        plt.close()
        visualizations['chroma'] = chroma_path
        
        plt.figure(figsize=(15, 5))
        plt.semilogy(librosa.times_like(features['spectral_centroid']), features['spectral_centroid'].T)
        plt.ylabel('Hz')
        plt.xlabel('Time')
        plt.title('Спектральный центроид')
        plt.tight_layout()
        centroid_path = os.path.join(output_dir, 'spectral_centroid.png')
        plt.savefig(centroid_path)
        plt.close()
        visualizations['spectral_centroid'] = centroid_path
        
        plt.figure(figsize=(15, 5))
        librosa.display.specshow(features['mfcc'], x_axis='time', sr=features['sr'])
        plt.colorbar()
        plt.title('MFCC')
        plt.tight_layout()
        mfcc_path = os.path.join(output_dir, 'mfcc.png')
        plt.savefig(mfcc_path)
        plt.close()
        visualizations['mfcc'] = mfcc_path
        
        plt.figure(figsize=(15, 5))
        plt.plot(librosa.times_like(features['onset_env']), features['onset_env'])
        plt.vlines(features['onset_times'], 0, features['onset_env'].max(), color='r', alpha=0.9, linestyle='--')
        plt.xlabel('Time')
        plt.ylabel('Onset Strength')
        plt.title('Onset Envelope')
        plt.tight_layout()
        onset_path = os.path.join(output_dir, 'onset.png')
        plt.savefig(onset_path)
        plt.close()
        visualizations['onset'] = onset_path
        
        plt.figure(figsize=(15, 5))
        D = librosa.amplitude_to_db(features['spectrogram'], ref=np.max)
        librosa.display.specshow(D, y_axis='log', x_axis='time', sr=features['sr'])
        plt.colorbar(format='%+2.0f dB')
        plt.title('Спектрограмма')
        plt.tight_layout()
        spectrogram_path = os.path.join(output_dir, 'spectrogram.png')
        plt.savefig(spectrogram_path)
        plt.close()
        visualizations['spectrogram'] = spectrogram_path
        
        return visualizations
    
    def align_with_midi(self, midi_onset_times):
        if self.y is None or self.sr is None:
            raise ValueError('Аудио файл не загружен')
        
        onset_env = librosa.onset.onset_strength(y=self.y, sr=self.sr)
        onset_frames = librosa.onset.onset_detect(onset_envelope=onset_env, sr=self.sr)
        audio_onset_times = librosa.frames_to_time(onset_frames, sr=self.sr)
        
        midi_to_audio_mapping = []
        
        for midi_time in midi_onset_times:
            if len(audio_onset_times) > 0:
                closest_audio_time = min(audio_onset_times, key=lambda x: abs(x - midi_time))
                time_diff = abs(midi_time - closest_audio_time)

            else:
                closest_audio_time = midi_time
                time_diff = 0
            
            midi_to_audio_mapping.append({
                'midi_time': midi_time,
                'audio_time': closest_audio_time,
                'time_diff': time_diff
            })
        
        return midi_to_audio_mapping
    
    def synthesize_midi(self, midi_path):
        if self.sr is None:
            self.sr = 44100
        
        try:
            pm = pretty_midi.PrettyMIDI(midi_path)
            midi_audio = pm.synthesize(fs=self.sr)

            return midi_audio
        except Exception as e:
            raise ValueError(f'Ошибка при синтезировании MIDI: {e}')
    
    def compare_audio_signals(self, audio1, audio2):
        min_length = min(len(audio1), len(audio2))
        audio1 = audio1[:min_length]
        audio2 = audio2[:min_length]
        
        audio1 = audio1 / np.max(np.abs(audio1))
        audio2 = audio2 / np.max(np.abs(audio2))
        
        S1 = np.abs(librosa.stft(audio1))
        S2 = np.abs(librosa.stft(audio2))
        
        chroma1 = librosa.feature.chroma_cqt(y=audio1, sr=self.sr)
        chroma2 = librosa.feature.chroma_cqt(y=audio2, sr=self.sr)
        
        correlation = np.mean([np.corrcoef(chroma1[i], chroma2[i])[0, 1] for i in range(12)])
        
        mse = np.mean((audio1 - audio2) ** 2)
        
        if mse > 0:
            snr = 10 * np.log10(np.mean(audio1 ** 2) / mse)

        else:
            snr = float('inf')
        
        return {
            'correlation': float(correlation),
            'mse': float(mse),
            'snr': float(snr)
        }
